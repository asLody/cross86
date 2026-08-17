use std::fmt::Write;

use capstone::prelude::*;
use iced_x86::{Formatter as _, NasmFormatter};

use crate::compile::{CompileResult, UnitRecord};

/// Infallible writeln to String — fmt::Write for String never errors.
macro_rules! wln {
    ($dst:expr) => {
        {
            let _ = writeln!($dst);
        }
    };
    ($dst:expr, $($arg:tt)*) => {
        {
            let _ = writeln!($dst, $($arg)*);
        }
    };
}

/// Format a compile result into the `.snap` text format.
pub fn format_snapshot(result: &CompileResult) -> Result<String, String> {
    let cs = Capstone::new()
        .arm64()
        .mode(arch::arm64::ArchMode::Arm)
        .build()
        .map_err(|e| format!("capstone init failed: {e}"))?;

    let total_x86: usize = result
        .snippets
        .iter()
        .map(|snippet| snippet.instructions.len())
        .sum();
    let total_host: usize = result
        .snippets
        .iter()
        .flat_map(|snippet| snippet.instructions.iter())
        .map(|r| r.host_words.len())
        .sum();

    let mut out = String::new();

    wln!(out, "; tso: {}", result.config.tso_name());
    wln!(out, "; features: {}", result.config.features_display());
    if result.config.precise_faults {
        wln!(out, "; precise_faults: true");
    }
    wln!(
        out,
        "; x86_count: {}, host_count: {}",
        total_x86,
        total_host,
    );

    let mut formatter = NasmFormatter::new();
    let mut x86_buf = String::new();

    for (si, snippet) in result.snippets.iter().enumerate() {
        if si > 0 {
            wln!(out);
            wln!(out, "--------");
        }

        if let Some(ir) = &snippet.ir {
            wln!(out);
            wln!(out, "======== lifted IR");
            out.push_str(&ir.lifted);
            wln!(out, "======== optimized IR");
            out.push_str(&ir.optimized);
            wln!(out, "======== AArch64");
        }

        let mut guest_offset: u64 = 0;

        for record in &snippet.instructions {
            x86_buf.clear();
            formatter.format(&record.x86_inst, &mut x86_buf);
            let x86_len = record.x86_inst.len();

            wln!(out);
            wln!(
                out,
                "@ {:<40} ; +0x{:02x} ({} {})",
                x86_buf,
                guest_offset,
                x86_len,
                if x86_len == 1 { "byte" } else { "bytes" },
            );
            format_arm64_block(
                &cs,
                &record.host_words,
                record.host_offset,
                result.config.show_host_offsets,
                &mut out,
            )?;
            guest_offset += x86_len as u64;
        }

        if let Some(unit) = &snippet.unit {
            format_unit(&cs, unit, &mut out)?;
        }
    }

    Ok(out)
}

/// Dump the whole emitted unit with a prologue/body/epilogue size breakdown.
///
/// Per-instruction listings hide the fixed glue around a unit, which is the
/// larger share of emitted code for short units.
fn format_unit(cs: &Capstone, unit: &UnitRecord, out: &mut String) -> Result<(), String> {
    let total = unit.words.len() as u32 * 4;
    let epilogue = unit.epilogue_offset.min(total);
    wln!(out);
    wln!(out, "======== whole unit");
    wln!(out, "; total: {total} bytes ({} words)", unit.words.len());
    wln!(
        out,
        "; prologue: {} bytes, body: {} bytes, epilogue: {} bytes",
        unit.body_start,
        epilogue.saturating_sub(unit.body_start),
        total - epilogue,
    );
    format_arm64_block(cs, &unit.words, 0, true, out)
}

fn format_arm64_block(
    cs: &Capstone,
    words: &[u32],
    host_offset: u32,
    show_host_offsets: bool,
    out: &mut String,
) -> Result<(), String> {
    let mut lines = Vec::with_capacity(words.len());
    for word in words {
        let bytes = word.to_le_bytes();
        match cs.disasm_count(&bytes, 0, 1) {
            Ok(insns) if !insns.is_empty() => {
                let insn = &insns.as_ref()[0];
                let mnemonic = insn.mnemonic().unwrap_or("???");
                let operands = insn.op_str().unwrap_or("");
                if operands.is_empty() {
                    lines.push(mnemonic.to_owned());
                } else {
                    lines.push(format!("{mnemonic} {operands}"));
                }
            }
            Ok(_) | Err(_) => {
                lines.push(format!(".inst 0x{word:08x}"));
            }
        }
    }

    normalize_host_literals(words, &mut lines);
    normalize_abs_blr_loads(&mut lines);

    for (idx, line) in lines.into_iter().enumerate() {
        if show_host_offsets {
            wln!(out, "  +0x{:04x}: {line}", host_offset + (idx as u32 * 4));
        } else {
            wln!(out, "  {line}");
        }
    }

    Ok(())
}

fn normalize_host_literals(words: &[u32], lines: &mut [String]) {
    for (load_index, &word) in words.iter().enumerate() {
        let Some((target_index, reg)) = ldr_x_literal_target(word, load_index, words.len()) else {
            continue;
        };
        if !words[load_index + 1..target_index]
            .iter()
            .copied()
            .any(|word| branch_reg(word) == Some(reg))
        {
            continue;
        }

        lines[target_index] = ".word <host-address:lo32>".to_owned();
        lines[target_index + 1] = ".word <host-address:hi32>".to_owned();
    }
}

fn ldr_x_literal_target(word: u32, index: usize, word_count: usize) -> Option<(usize, u8)> {
    if word & 0xff00_0000 != 0x5800_0000 {
        return None;
    }

    let imm19 = ((word >> 5) & 0x7_ffff) as i32;
    let signed_offset = (imm19 << 13) >> 13;
    let target = i64::try_from(index).ok()? + i64::from(signed_offset);
    let target = usize::try_from(target).ok()?;
    (target > index && target + 1 < word_count).then_some((target, (word & 0x1f) as u8))
}

fn branch_reg(word: u32) -> Option<u8> {
    let opcode = word & 0xffff_fc1f;
    matches!(opcode, 0xd61f_0000 | 0xd63f_0000).then_some(((word >> 5) & 0x1f) as u8)
}

fn normalize_abs_blr_loads(lines: &mut [String]) {
    for window_start in 0..lines.len().saturating_sub(3) {
        let Some(reg0) = mov_immediate_reg(&lines[window_start], "mov ") else {
            continue;
        };
        let Some(reg1) = mov_immediate_reg(&lines[window_start + 1], "movk ") else {
            continue;
        };
        let Some(reg2) = mov_immediate_reg(&lines[window_start + 2], "movk ") else {
            continue;
        };
        let Some(reg3) = blr_reg(&lines[window_start + 3]) else {
            continue;
        };
        if reg0 != reg1 || reg0 != reg2 || reg0 != reg3 {
            continue;
        }
        if !lines[window_start + 1].contains("lsl #16")
            || !lines[window_start + 2].contains("lsl #32")
        {
            continue;
        }

        let reg = reg0.to_owned();
        lines[window_start] = format!("mov {reg}, #<abs:lo16>");
        lines[window_start + 1] = format!("movk {reg}, #<abs:mid16>, lsl #16");
        lines[window_start + 2] = format!("movk {reg}, #<abs:hi16>, lsl #32");
    }
}

fn mov_immediate_reg<'a>(line: &'a str, mnemonic: &str) -> Option<&'a str> {
    let rest = line.strip_prefix(mnemonic)?;
    let (reg, immediate) = rest.split_once(", #")?;
    if reg.starts_with('x') && !immediate.is_empty() {
        Some(reg)
    } else {
        None
    }
}

fn blr_reg(line: &str) -> Option<&str> {
    let reg = line.strip_prefix("blr ")?;
    if reg.starts_with('x') {
        Some(reg)
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::normalize_host_literals;

    #[test]
    fn normalizes_literal_used_as_branch_target() {
        let words = [0x5800_0042, 0xd61f_0040, 0x89ab_cdef, 0x0123_4567];
        let mut lines = words.map(|word| format!(".inst 0x{word:08x}"));

        normalize_host_literals(&words, &mut lines);

        assert_eq!(lines[2], ".word <host-address:lo32>");
        assert_eq!(lines[3], ".word <host-address:hi32>");
    }

    #[test]
    fn preserves_non_branch_literals() {
        let words = [0x5800_0042, 0xd503_201f, 0x89ab_cdef, 0x0123_4567];
        let original = words.map(|word| format!(".inst 0x{word:08x}"));
        let mut lines = original.clone();

        normalize_host_literals(&words, &mut lines);

        assert_eq!(lines, original);
    }
}
