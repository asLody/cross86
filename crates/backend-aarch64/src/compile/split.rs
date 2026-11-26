use alloc::vec::Vec;

use crate::link::PendingLink;

const NOP_WORD: u32 = 0xD503_201F;
const PC_REL_OP0_MASK: u32 = (1 << 0x10)
    | (1 << 0x14)
    | (1 << 0x15)
    | (1 << 0x16)
    | (1 << 0x17)
    | (1 << 0x18)
    | (1 << 0x1C);

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub(crate) enum SplitFixupKind {
    Branch26,
    Branch19,
    Adr,
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub(crate) struct SplitFixup {
    pub(crate) word_index: u32,
    pub(crate) kind: SplitFixupKind,
    pub(crate) hot_to_cold: bool,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) struct SplitPlan {
    pub(crate) split_offset: u32,
    pub(crate) fixups: Vec<SplitFixup>,
}

impl SplitPlan {
    pub(crate) fn build(
        words: &[u32],
        epilogue_offset: u32,
        literal_pool_offset: Option<u32>,
        pending_links: &[PendingLink],
    ) -> Option<Self> {
        if epilogue_offset == 0 || epilogue_offset & 3 != 0 {
            return None;
        }
        let split_words = (epilogue_offset / 4) as usize;
        if split_words == 0 || split_words >= words.len() {
            return None;
        }

        let hot_code_end = match literal_pool_offset {
            Some(offset) => {
                if offset & 3 != 0 {
                    return None;
                }
                let word = (offset / 4) as usize;
                if word > split_words {
                    return None;
                }
                word
            }
            None => split_words,
        };

        let trailing_nop_start = if hot_code_end == split_words {
            let mut end = split_words;
            while end > 0 && words[end - 1] == NOP_WORD {
                end -= 1;
            }
            if end == 0 {
                return None;
            }
            let last_word = words[end - 1];
            let last_byte = u32::try_from((end - 1).checked_mul(4)?).ok()?;
            let is_link_bl = (last_word & 0xFC00_0000) == 0x9400_0000
                && pending_links.iter().any(|link| link.site_offset == last_byte);
            if !is_unconditional_terminator(last_word) && !is_link_bl {
                return None;
            }
            end
        } else {
            hot_code_end
        };

        let mut prev_veneer = 0_usize;
        let mut veneers_sorted = true;
        let mut all_veneers_cold = true;
        for (i, link) in pending_links.iter().enumerate() {
            if link.veneer_offset & 3 != 0 {
                return None;
            }
            let base = (link.veneer_offset / 4) as usize;
            if base + 4 > words.len() {
                return None;
            }
            if base < split_words {
                all_veneers_cold = false;
            }
            let data_word = base + 2;
            if i > 0 && data_word < prev_veneer {
                veneers_sorted = false;
            }
            prev_veneer = data_word;
        }

        let mut fixups = Vec::with_capacity(pending_links.len().saturating_add(2).min(16));
        if all_veneers_cold && veneers_sorted {
            scan_range(
                words,
                0,
                hot_code_end,
                true,
                split_words,
                epilogue_offset,
                trailing_nop_start,
                &mut fixups,
            )?;
            let mut cursor = split_words;
            for link in pending_links {
                let data_word = (link.veneer_offset / 4) as usize + 2;
                if data_word > cursor {
                    scan_range(
                        words,
                        cursor,
                        data_word.min(words.len()),
                        false,
                        split_words,
                        epilogue_offset,
                        trailing_nop_start,
                        &mut fixups,
                    )?;
                }
                cursor = cursor.max((data_word + 2).min(words.len()));
            }
            if cursor < words.len() {
                scan_range(
                    words,
                    cursor,
                    words.len(),
                    false,
                    split_words,
                    epilogue_offset,
                    trailing_nop_start,
                    &mut fixups,
                )?;
            }
        } else {
            let mut veneer_data_words = Vec::with_capacity(pending_links.len());
            for link in pending_links {
                veneer_data_words.push((link.veneer_offset / 4) as usize + 2);
            }
            veneer_data_words.sort_unstable();
            veneer_data_words.dedup();
            scan_range_skipping_veneers(
                words,
                0,
                hot_code_end,
                true,
                split_words,
                epilogue_offset,
                trailing_nop_start,
                &veneer_data_words,
                &mut fixups,
            )?;
            scan_range_skipping_veneers(
                words,
                split_words,
                words.len(),
                false,
                split_words,
                epilogue_offset,
                trailing_nop_start,
                &veneer_data_words,
                &mut fixups,
            )?;
        }

        Some(Self {
            split_offset: epilogue_offset,
            fixups,
        })
    }

    pub(crate) fn apply(&self, hot_dst: &mut [u32], cold_dst: &mut [u32], gap_bytes: u32) -> bool {
        if gap_bytes == 0 {
            return true;
        }
        if gap_bytes & 3 != 0 || self.split_offset & 3 != 0 {
            return false;
        }
        let split_words = (self.split_offset / 4) as usize;
        if hot_dst.len() != split_words {
            return false;
        }
        let gap_words = i64::from(gap_bytes / 4);
        let gap_bytes_i64 = i64::from(gap_bytes);

        for fixup in &self.fixups {
            let idx = fixup.word_index as usize;
            let word = if fixup.hot_to_cold {
                let Some(&word) = hot_dst.get(idx) else {
                    return false;
                };
                word
            } else {
                let Some(cold_idx) = idx.checked_sub(split_words) else {
                    return false;
                };
                let Some(&word) = cold_dst.get(cold_idx) else {
                    return false;
                };
                word
            };
            let delta_words = if fixup.hot_to_cold {
                gap_words
            } else {
                -gap_words
            };
            let delta_bytes = if fixup.hot_to_cold {
                gap_bytes_i64
            } else {
                -gap_bytes_i64
            };
            if relocate_word(word, fixup.kind, delta_words, delta_bytes).is_none() {
                return false;
            }
        }

        for fixup in &self.fixups {
            let idx = fixup.word_index as usize;
            let delta_words = if fixup.hot_to_cold {
                gap_words
            } else {
                -gap_words
            };
            let delta_bytes = if fixup.hot_to_cold {
                gap_bytes_i64
            } else {
                -gap_bytes_i64
            };
            if fixup.hot_to_cold {
                let Some(slot) = hot_dst.get_mut(idx) else {
                    return false;
                };
                let Some(patched) = relocate_word(*slot, fixup.kind, delta_words, delta_bytes)
                else {
                    return false;
                };
                *slot = patched;
            } else {
                let Some(cold_idx) = idx.checked_sub(split_words) else {
                    return false;
                };
                let Some(slot) = cold_dst.get_mut(cold_idx) else {
                    return false;
                };
                let Some(patched) = relocate_word(*slot, fixup.kind, delta_words, delta_bytes)
                else {
                    return false;
                };
                *slot = patched;
            }
        }
        true
    }
}

pub(crate) fn relocate_branch26_if_cross_cut(
    word: u32,
    site_offset: u32,
    split_offset: u32,
    gap_bytes: u32,
) -> Option<u32> {
    if gap_bytes == 0 {
        return Some(word);
    }
    if site_offset & 3 != 0 || split_offset & 3 != 0 || gap_bytes & 3 != 0 {
        return None;
    }
    let delta_words = decode_branch26(word)?;
    let site_word = i64::from(site_offset / 4);
    let split_word = i64::from(split_offset / 4);
    let target_word = site_word.checked_add(delta_words)?;
    let site_in_hot = site_word < split_word;
    let target_in_hot = target_word < split_word;
    if site_in_hot == target_in_hot {
        return Some(word);
    }
    let shift = i64::from(gap_bytes / 4);
    let signed_shift = if site_in_hot { shift } else { -shift };
    encode_branch26(word, delta_words.checked_add(signed_shift)?)
}

fn relocate_word(
    word: u32,
    kind: SplitFixupKind,
    delta_words: i64,
    delta_bytes: i64,
) -> Option<u32> {
    match kind {
        SplitFixupKind::Branch26 => {
            let old = decode_branch26(word)?;
            encode_branch26(word, old.checked_add(delta_words)?)
        }
        SplitFixupKind::Branch19 => {
            let old = decode_branch19(word)?;
            encode_branch19(word, old.checked_add(delta_words)?)
        }
        SplitFixupKind::Adr => {
            let old = decode_adr(word)?;
            encode_adr(word, old.checked_add(delta_bytes)?)
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn scan_range(
    words: &[u32],
    range_start: usize,
    range_end: usize,
    in_hot: bool,
    split_words: usize,
    epilogue_offset: u32,
    trailing_nop_start: usize,
    fixups: &mut Vec<SplitFixup>,
) -> Option<()> {
    let total_len = words.len();
    for (offset, &word) in words[range_start..range_end].iter().enumerate() {
        if (PC_REL_OP0_MASK >> ((word >> 24) & 0x1F)) & 1 == 0 {
            continue;
        }
        let index = range_start + offset;
        if is_adrp(word) {
            return None;
        }
        if let Some(delta_words) = decode_branch26(word) {
            let target = checked_word_target(index, delta_words, total_len)?;
            if trailing_nop_start < split_words
                && target >= trailing_nop_start
                && target < split_words
            {
                return None;
            }
            let target_in_hot = target < split_words;
            if in_hot != target_in_hot {
                fixups.push(SplitFixup {
                    word_index: u32::try_from(index).ok()?,
                    kind: SplitFixupKind::Branch26,
                    hot_to_cold: in_hot,
                });
            }
        } else if let Some(delta_words) = decode_branch19(word) {
            let target = checked_word_target(index, delta_words, total_len)?;
            if trailing_nop_start < split_words
                && target >= trailing_nop_start
                && target < split_words
            {
                return None;
            }
            let target_in_hot = target < split_words;
            if in_hot != target_in_hot {
                fixups.push(SplitFixup {
                    word_index: u32::try_from(index).ok()?,
                    kind: SplitFixupKind::Branch19,
                    hot_to_cold: in_hot,
                });
            }
        } else if let Some(delta_bytes) = decode_adr(word) {
            let site_bytes = i64::try_from(index.checked_mul(4)?).ok()?;
            let target_bytes = site_bytes.checked_add(delta_bytes)?;
            let total_bytes = i64::try_from(total_len.checked_mul(4)?).ok()?;
            if target_bytes < 0 || target_bytes >= total_bytes {
                return None;
            }
            let target_in_hot = (target_bytes as u64) < u64::from(epilogue_offset);
            if in_hot != target_in_hot {
                fixups.push(SplitFixup {
                    word_index: u32::try_from(index).ok()?,
                    kind: SplitFixupKind::Adr,
                    hot_to_cold: in_hot,
                });
            }
        } else if let Some(delta_words) = decode_tbz_tbnz(word) {
            let target = checked_word_target(index, delta_words, total_len)?;
            if trailing_nop_start < split_words
                && target >= trailing_nop_start
                && target < split_words
            {
                return None;
            }
            let target_in_hot = target < split_words;
            if in_hot != target_in_hot {
                return None;
            }
        } else if let Some(delta_words) = decode_ldr_literal(word) {
            let target = checked_word_target(index, delta_words, total_len)?;
            let target_in_hot = target < split_words;
            if in_hot != target_in_hot {
                return None;
            }
        }
    }
    Some(())
}

#[allow(clippy::too_many_arguments)]
fn scan_range_skipping_veneers(
    words: &[u32],
    range_start: usize,
    range_end: usize,
    in_hot: bool,
    split_words: usize,
    epilogue_offset: u32,
    trailing_nop_start: usize,
    veneer_data_words: &[usize],
    fixups: &mut Vec<SplitFixup>,
) -> Option<()> {
    let mut cursor = range_start;
    for &data_word in veneer_data_words {
        if data_word + 2 <= cursor {
            continue;
        }
        if data_word >= range_end {
            break;
        }
        if data_word > cursor {
            scan_range(
                words,
                cursor,
                data_word,
                in_hot,
                split_words,
                epilogue_offset,
                trailing_nop_start,
                fixups,
            )?;
        }
        cursor = cursor.max((data_word + 2).min(range_end));
    }
    if cursor < range_end {
        scan_range(
            words,
            cursor,
            range_end,
            in_hot,
            split_words,
            epilogue_offset,
            trailing_nop_start,
            fixups,
        )?;
    }
    Some(())
}

fn checked_word_target(index: usize, delta_words: i64, len: usize) -> Option<usize> {
    let target = i64::try_from(index).ok()?.checked_add(delta_words)?;
    let target = usize::try_from(target).ok()?;
    (target < len).then_some(target)
}

#[inline]
fn sign_extend(raw: u32, bits: u32) -> i64 {
    let shift = 64 - bits;
    ((u64::from(raw) << shift) as i64) >> shift
}

#[inline]
fn is_unconditional_terminator(word: u32) -> bool {
    (word & 0xFC00_0000) == 0x1400_0000
        || (word & 0xFFFF_FC1F) == 0xD61F_0000
        || (word & 0xFFFF_FC1F) == 0xD65F_0000
        || (word & 0xFFE0_001F) == 0xD420_0000
        || (word & 0xFFE0_001F) == 0xD440_0000
        || (word & 0xFFFF_0000) == 0x0000_0000
}

#[inline]
fn is_adrp(word: u32) -> bool {
    (word & 0x9F00_0000) == 0x9000_0000
}

#[inline]
fn decode_branch26(word: u32) -> Option<i64> {
    let op = word & 0xFC00_0000;
    if op == 0x1400_0000 || op == 0x9400_0000 {
        Some(sign_extend(word & 0x03FF_FFFF, 26))
    } else {
        None
    }
}

#[inline]
fn encode_branch26(word: u32, delta_words: i64) -> Option<u32> {
    const MIN: i64 = -(1_i64 << 25);
    const MAX: i64 = (1_i64 << 25) - 1;
    if !(MIN..=MAX).contains(&delta_words) {
        return None;
    }
    Some((word & 0xFC00_0000) | ((delta_words as u32) & 0x03FF_FFFF))
}

#[inline]
fn decode_branch19(word: u32) -> Option<i64> {
    if (word & 0xFF00_0010) == 0x5400_0000 || (word & 0x7E00_0000) == 0x3400_0000 {
        Some(sign_extend((word >> 5) & 0x7_FFFF, 19))
    } else {
        None
    }
}

#[inline]
fn encode_branch19(word: u32, delta_words: i64) -> Option<u32> {
    const MIN: i64 = -(1_i64 << 18);
    const MAX: i64 = (1_i64 << 18) - 1;
    if !(MIN..=MAX).contains(&delta_words) {
        return None;
    }
    Some((word & 0xFF00_001F) | (((delta_words as u32) & 0x7_FFFF) << 5))
}

#[inline]
fn decode_adr(word: u32) -> Option<i64> {
    if (word & 0x9F00_0000) == 0x1000_0000 {
        let immlo = (word >> 29) & 0x3;
        let immhi = (word >> 5) & 0x7_FFFF;
        Some(sign_extend((immhi << 2) | immlo, 21))
    } else {
        None
    }
}

#[inline]
fn encode_adr(word: u32, delta_bytes: i64) -> Option<u32> {
    const MIN: i64 = -(1_i64 << 20);
    const MAX: i64 = (1_i64 << 20) - 1;
    if !(MIN..=MAX).contains(&delta_bytes) {
        return None;
    }
    let raw = (delta_bytes as u32) & 0x1F_FFFF;
    let immlo = raw & 0x3;
    let immhi = (raw >> 2) & 0x7_FFFF;
    Some((word & 0x9F00_001F) | (immlo << 29) | (immhi << 5))
}

#[inline]
fn decode_tbz_tbnz(word: u32) -> Option<i64> {
    if (word & 0x7E00_0000) == 0x3600_0000 {
        Some(sign_extend((word >> 5) & 0x3FFF, 14))
    } else {
        None
    }
}

#[inline]
fn decode_ldr_literal(word: u32) -> Option<i64> {
    if (word & 0x3B00_0000) == 0x1800_0000 {
        Some(sign_extend((word >> 5) & 0x7_FFFF, 19))
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use aarch64_asm::enc;

    #[test]
    fn relocates_cross_cut_branches_and_adr_and_rejects_adrp() {
        let words = [
            enc::cbz(1, 0, 3),
            enc::bl(4),
            enc::b(2),
            enc::adr(1, -12),
            enc::b(-3),
            enc::ret(30),
        ];
        let plan = SplitPlan::build(&words, 12, None, &[])
            .unwrap_or_else(|| panic!("valid split plan expected"));
        assert_eq!(plan.fixups.len(), 5);

        let mut hot = words[..3].to_vec();
        let mut cold = words[3..].to_vec();
        assert!(plan.apply(&mut hot, &mut cold, 64));

        assert_eq!(hot[0], enc::cbz(1, 0, 3 + 16));
        assert_eq!(hot[1], enc::bl(4 + 16));
        assert_eq!(hot[2], enc::b(2 + 16));
        assert_eq!(cold[0], enc::adr(1, -12 - 64));
        assert_eq!(cold[1], enc::b(-3 - 16));
        assert_eq!(cold[2], enc::ret(30));

        assert_eq!(
            relocate_branch26_if_cross_cut(enc::bl(4), 4, 12, 64),
            Some(enc::bl(20))
        );
        assert_eq!(
            relocate_branch26_if_cross_cut(enc::b(-1), 16, 12, 64),
            Some(enc::b(-1))
        );

        let with_adrp = [enc::adrp(0, 0), enc::ret(30), enc::ret(30)];
        assert!(SplitPlan::build(&with_adrp, 8, None, &[]).is_none());

        let with_cross_tbz = [enc::tbz(0, 0, 0, 2), enc::ret(30), enc::ret(30)];
        assert!(SplitPlan::build(&with_cross_tbz, 8, None, &[]).is_none());

        let with_link_bl = [
            enc::nop(),
            enc::bl(1),
            enc::ret(30),
            enc::ldr_literal(1, 16, 2),
            enc::br(16),
            0,
            0,
        ];
        let link = PendingLink {
            site_offset: 4,
            veneer_offset: 12,
            fallback_word: enc::bl(1),
            target_rip: 0x2000,
            exit_rip: 0x1000,
            exit_tag: runtime::execution::ExitTag::Branch,
        };
        let plan = SplitPlan::build(&with_link_bl, 8, None, &[link])
            .unwrap_or_else(|| panic!("link BL terminator must split"));
        assert_eq!(plan.fixups.len(), 1);
    }

    #[test]
    fn real_compiled_units_produce_valid_split_plans() {
        let code = [
            0x48, 0x8b, 0x07,
            0x48, 0x01, 0xc0,
            0x48, 0x89, 0x06,
            0x75, 0x05,
            0xe9, 0x20, 0x00, 0x00, 0x00,
            0xc3,
        ];
        let output = crate::compile::tests::compile_for_split_test(&code);
        assert!(output.split_plan.is_some());
        let plan = output.split_plan.as_ref().unwrap_or_else(|| unreachable!());
        let words = output.code_words();
        let split_words = (plan.split_offset / 4) as usize;
        let mut hot = words[..split_words].to_vec();
        let mut cold = words[split_words..].to_vec();
        assert!(plan.apply(&mut hot, &mut cold, 1024));
    }

    #[test]
    fn pc_rel_op0_mask_covers_all_pc_relative_decoders() {
        for top in 0_u32..=255 {
            let word = top << 24;
            let matches_any = is_adrp(word)
                || decode_branch26(word).is_some()
                || decode_branch19(word).is_some()
                || decode_adr(word).is_some()
                || decode_tbz_tbnz(word).is_some()
                || decode_ldr_literal(word).is_some();
            if matches_any {
                assert_ne!((PC_REL_OP0_MASK >> ((word >> 24) & 0x1F)) & 1, 0);
            }
        }
    }
}
