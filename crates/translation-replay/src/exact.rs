use std::cmp::Reverse;
use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};

use capstone::arch;
use capstone::prelude::*;
use translation_trace::{CodeMapping, SourceLocation, TraceHeader, Unit};

use crate::Captured;
use crate::fex::{Block, test_name, unit_blocks};

const ASSEMBLY_REPORT_LIMIT: usize = 100;

pub struct Comparison {
    report: PathBuf,
    fex: BTreeMap<String, FexResult>,
    rows: Vec<Row>,
    blocks: Vec<BlockRow>,
    require_complete: bool,
}

struct FexResult {
    instructions: Vec<String>,
}

struct Row {
    test: String,
    pid: u32,
    unit: u64,
    guest_rip: u64,
    guest_instructions: u16,
    cross_words: u32,
    cross_hot_words: u32,
    cross_fault_words: u32,
    fex_words: u32,
    image: String,
    file_offset: Option<u64>,
    cross_assembly: Vec<String>,
    fex_assembly: Vec<String>,
}

struct BlockRow {
    test: String,
    pid: u32,
    unit: u64,
    block: usize,
    guest_rip: u64,
    guest_end: u64,
    guest_instructions: u16,
    mapped: bool,
    cross_words: u32,
    fex_words: u32,
    image: String,
    file_offset: Option<u64>,
    x86_assembly: Vec<String>,
    cross_assembly: Vec<String>,
    fex_assembly: Vec<String>,
}

impl BlockRow {
    fn delta(&self) -> i64 {
        i64::from(self.cross_words) - i64::from(self.fex_words)
    }
}

impl Row {
    fn delta(&self) -> i64 {
        i64::from(self.cross_words) - i64::from(self.fex_words)
    }

    fn hot_delta(&self) -> i64 {
        i64::from(self.cross_hot_words) - i64::from(self.fex_words)
    }
}

impl Comparison {
    pub fn new(results: &Path, report: &Path, require_complete: bool) -> Result<Self, String> {
        Ok(Self {
            report: report.to_owned(),
            fex: parse_results(results)?,
            rows: Vec::new(),
            blocks: Vec::new(),
            require_complete,
        })
    }

    pub fn add(
        &mut self,
        index: usize,
        header: Option<&TraceHeader>,
        unit: &Unit,
        captured: &Captured,
    ) -> Result<usize, String> {
        let blocks = unit_blocks(unit)?;
        let body_start = captured.metrics.body_word_offset as usize;
        let body_end = (captured.metrics.epilogue_byte_offset / 4) as usize;
        let data_end = captured
            .literal_pool_offset
            .and_then(|offset| usize::try_from(offset / 4).ok())
            .unwrap_or(body_end)
            .clamp(body_start, body_end);
        let hot_end = captured
            .atomic_fallback_offset
            .and_then(|offset| usize::try_from(offset / 4).ok())
            .unwrap_or(data_end)
            .clamp(body_start, data_end);
        let block_ranges = block_ranges(
            &blocks,
            &captured.code_map,
            body_start,
            hot_end,
            unit.sequence,
        )?;
        let mut fex_words = 0_u32;
        let mut fex_assembly = Vec::new();
        for (block_index, block) in blocks.iter().enumerate() {
            let test = test_name(index + block_index, header, unit, block_index);
            let fex = self
                .fex
                .remove(&test)
                .ok_or_else(|| format!("FEX result is missing exact block {test}"))?;
            fex_words = fex_words.saturating_add(fex.instructions.len() as u32);
            fex_assembly.push(format!(
                "; block {block_index} guest={:#x} instructions={}",
                block.guest_rip, block.instructions
            ));
            fex_assembly.extend(fex.instructions.iter().cloned());
            let ranges = &block_ranges[block_index];
            let mut cross = Vec::new();
            for range in ranges {
                cross.extend_from_slice(captured.code_words.get(range.clone()).ok_or_else(
                    || {
                        format!(
                            "invalid cross86 block range for unit {} block {block_index}",
                            unit.sequence
                        )
                    },
                )?);
            }
            let pid = header.map_or(0, |header| header.process_id);
            self.blocks.push(BlockRow {
                test,
                pid,
                unit: unit.sequence,
                block: block_index,
                guest_rip: block.guest_rip,
                guest_end: block.guest_end,
                guest_instructions: block.instructions,
                mapped: !ranges.is_empty(),
                cross_words: u32::try_from(cross.len()).unwrap_or(u32::MAX),
                fex_words: u32::try_from(fex.instructions.len()).unwrap_or(u32::MAX),
                image: source_text(unit.source.as_ref()),
                file_offset: block_file_offset(unit, block),
                x86_assembly: block.assembly.clone(),
                cross_assembly: disassemble(&cross)?,
                fex_assembly: fex.instructions,
            });
        }
        let body = captured
            .code_words
            .get(body_start..data_end)
            .ok_or_else(|| format!("invalid cross86 body range for unit {}", unit.sequence))?;
        let cross_hot_words = u32::try_from(hot_end - body_start).unwrap_or(u32::MAX);
        let cross_fault_words = u32::try_from(data_end - hot_end).unwrap_or(u32::MAX);
        let pid = header.map_or(0, |header| header.process_id);
        self.rows.push(Row {
            test: format!("p{pid}-u{}", unit.sequence),
            pid,
            unit: unit.sequence,
            guest_rip: unit.request.guest_rip,
            guest_instructions: captured.metrics.guest_instructions,
            cross_words: body.len() as u32,
            cross_hot_words,
            cross_fault_words,
            fex_words,
            image: source_text(unit.source.as_ref()),
            file_offset: unit.source.as_ref().map(|source| source.file_offset),
            cross_assembly: disassemble(body)?,
            fex_assembly,
        });
        Ok(blocks.len())
    }

    pub fn finish(mut self) -> Result<(), String> {
        if self.require_complete && !self.fex.is_empty() {
            return Err(format!(
                "{} FEX exact results were not matched to trace units",
                self.fex.len()
            ));
        }
        if self.report.exists() {
            fs::remove_dir_all(&self.report).map_err(|error| {
                format!(
                    "failed to replace exact comparison report {}: {error}",
                    self.report.display()
                )
            })?;
        }
        fs::create_dir_all(&self.report).map_err(|error| {
            format!(
                "failed to create exact comparison report {}: {error}",
                self.report.display()
            )
        })?;
        self.rows.sort_by_key(|row| {
            (
                Reverse(row.hot_delta()),
                Reverse(row.cross_hot_words),
                row.test.clone(),
            )
        });
        self.blocks.sort_by_key(|row| {
            (
                Reverse(row.delta()),
                Reverse(row.cross_words),
                row.test.clone(),
            )
        });
        write_units(&self.report.join("units.tsv"), &self.rows)?;
        write_blocks(&self.report.join("blocks.tsv"), &self.blocks)?;
        write_summary(&self.report.join("summary.txt"), &self.rows)?;
        write_assembly(&self.report.join("largest-differences.txt"), &self.rows)?;
        write_block_assembly(
            &self.report.join("largest-block-differences.txt"),
            &self.blocks,
        )?;
        Ok(())
    }
}

fn block_ranges(
    blocks: &[Block],
    code_map: &[CodeMapping],
    body_start: usize,
    hot_end: usize,
    _unit: u64,
) -> Result<Vec<Vec<std::ops::Range<usize>>>, String> {
    let mut ranges = vec![Vec::new(); blocks.len()];
    for (index, mapping) in code_map.iter().enumerate() {
        let start = (mapping.host_word as usize).max(body_start);
        let end = code_map
            .get(index + 1)
            .map_or(hot_end, |next| next.host_word as usize)
            .min(hot_end);
        if start >= hot_end || start >= end {
            continue;
        }
        let Some(block_index) = blocks.iter().position(|block| {
            block.guest_rip <= mapping.guest_rip && mapping.guest_rip < block.guest_end
        }) else {
            continue;
        };
        ranges[block_index].push(start..end);
    }
    if let Some(first) = ranges
        .iter_mut()
        .filter_map(|ranges| ranges.first_mut())
        .min_by_key(|range| range.start)
    {
        first.start = body_start;
    }
    Ok(ranges)
}

fn block_file_offset(unit: &Unit, block: &Block) -> Option<u64> {
    let source = unit.source.as_ref()?;
    if block.guest_rip >= unit.request.guest_rip {
        source
            .file_offset
            .checked_add(block.guest_rip - unit.request.guest_rip)
    } else {
        source
            .file_offset
            .checked_sub(unit.request.guest_rip - block.guest_rip)
    }
}

fn parse_results(path: &Path) -> Result<BTreeMap<String, FexResult>, String> {
    let text = fs::read_to_string(path).map_err(|error| {
        format!(
            "failed to read FEX exact results {}: {error}",
            path.display()
        )
    })?;
    let mut results = BTreeMap::new();
    let mut current = None;
    let mut assembly = Vec::new();
    let mut in_assembly = false;
    for line in text.lines() {
        let trimmed = line.trim();
        if current.is_none()
            && trimmed.starts_with('"')
            && trimmed.ends_with("{")
            && let Some((name, _)) = trimmed[1..].split_once('"')
            && !name.is_empty()
        {
            current = Some(name.to_owned());
            assembly.clear();
            in_assembly = false;
            continue;
        }
        if current.is_some() && trimmed.starts_with("\"ExpectedArm64ASM\"") {
            in_assembly = true;
            continue;
        }
        if in_assembly && trimmed == "]" {
            in_assembly = false;
            continue;
        }
        if in_assembly {
            let line = trimmed
                .strip_prefix('"')
                .and_then(|line| line.strip_suffix(',').or(Some(line)))
                .and_then(|line| line.strip_suffix('"'))
                .ok_or_else(|| format!("invalid FEX assembly line {trimmed:?}"))?;
            assembly.push(unescape_json(line)?);
            continue;
        }
        if current.is_some()
            && (trimmed == "}," || trimmed == "}")
            && let Some(name) = current.take()
        {
            if results
                .insert(
                    name.clone(),
                    FexResult {
                        instructions: assembly.clone(),
                    },
                )
                .is_some()
            {
                return Err(format!("duplicate FEX exact result {name}"));
            }
        }
    }
    if let Some(name) = current {
        return Err(format!("unterminated FEX exact result {name}"));
    }
    if results.is_empty() {
        return Err("FEX exact result file contained no tests".to_owned());
    }
    Ok(results)
}

fn unescape_json(text: &str) -> Result<String, String> {
    let mut output = String::with_capacity(text.len());
    let mut chars = text.chars();
    while let Some(ch) = chars.next() {
        if ch != '\\' {
            output.push(ch);
            continue;
        }
        match chars.next() {
            Some('"') => output.push('"'),
            Some('\\') => output.push('\\'),
            Some('/') => output.push('/'),
            Some('b') => output.push('\u{0008}'),
            Some('f') => output.push('\u{000c}'),
            Some('n') => output.push('\n'),
            Some('r') => output.push('\r'),
            Some('t') => output.push('\t'),
            Some(escape) => return Err(format!("unsupported JSON escape \\{escape}")),
            None => return Err("trailing JSON escape".to_owned()),
        }
    }
    Ok(output)
}

fn disassemble(words: &[u32]) -> Result<Vec<String>, String> {
    let capstone = Capstone::new()
        .arm64()
        .mode(arch::arm64::ArchMode::Arm)
        .build()
        .map_err(|error| format!("capstone init failed: {error}"))?;
    words
        .iter()
        .map(|word| {
            let bytes = word.to_le_bytes();
            let instructions = capstone
                .disasm_count(&bytes, 0, 1)
                .map_err(|error| format!("capstone disassembly failed: {error}"))?;
            let Some(instruction) = instructions.as_ref().first() else {
                return Ok(format!(".inst 0x{word:08x}"));
            };
            let mnemonic = instruction.mnemonic().unwrap_or("???");
            let operands = instruction.op_str().unwrap_or("");
            Ok(if operands.is_empty() {
                mnemonic.to_owned()
            } else {
                format!("{mnemonic} {operands}")
            })
        })
        .collect()
}

fn write_units(path: &Path, rows: &[Row]) -> Result<(), String> {
    let mut output = BufWriter::new(
        File::create(path)
            .map_err(|error| format!("failed to create {}: {error}", path.display()))?,
    );
    writeln!(
        output,
        "test\tpid\tunit\tguest_rip\tguest_instructions\tcross_hot_words\tcross_fault_words\tcross_words\tfex_words\thot_delta\tdelta\thot_ratio\tratio\timage\tfile_offset"
    )
    .map_err(|error| format!("failed to write {}: {error}", path.display()))?;
    for row in rows {
        writeln!(
            output,
            "{}\t{}\t{}\t{:#x}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{:.6}\t{:.6}\t{}\t{}",
            row.test,
            row.pid,
            row.unit,
            row.guest_rip,
            row.guest_instructions,
            row.cross_hot_words,
            row.cross_fault_words,
            row.cross_words,
            row.fex_words,
            row.hot_delta(),
            row.delta(),
            f64::from(row.cross_hot_words) / f64::from(row.fex_words.max(1)),
            f64::from(row.cross_words) / f64::from(row.fex_words.max(1)),
            clean(&row.image),
            row.file_offset
                .map_or_else(String::new, |offset| format!("{offset:#x}")),
        )
        .map_err(|error| format!("failed to write {}: {error}", path.display()))?;
    }
    output
        .flush()
        .map_err(|error| format!("failed to flush {}: {error}", path.display()))
}

fn write_blocks(path: &Path, rows: &[BlockRow]) -> Result<(), String> {
    let mut output = BufWriter::new(
        File::create(path)
            .map_err(|error| format!("failed to create {}: {error}", path.display()))?,
    );
    writeln!(
        output,
        "test\tpid\tunit\tblock\tguest_rip\tguest_end\tguest_instructions\tmapped\tcross_words\tfex_words\tdelta\tratio\timage\tfile_offset"
    )
    .map_err(|error| format!("failed to write {}: {error}", path.display()))?;
    for row in rows {
        writeln!(
            output,
            "{}\t{}\t{}\t{}\t{:#x}\t{:#x}\t{}\t{}\t{}\t{}\t{}\t{:.6}\t{}\t{}",
            row.test,
            row.pid,
            row.unit,
            row.block,
            row.guest_rip,
            row.guest_end,
            row.guest_instructions,
            row.mapped,
            row.cross_words,
            row.fex_words,
            row.delta(),
            f64::from(row.cross_words) / f64::from(row.fex_words.max(1)),
            clean(&row.image),
            row.file_offset
                .map_or_else(String::new, |offset| format!("{offset:#x}")),
        )
        .map_err(|error| format!("failed to write {}: {error}", path.display()))?;
    }
    output
        .flush()
        .map_err(|error| format!("failed to flush {}: {error}", path.display()))
}

fn write_summary(path: &Path, rows: &[Row]) -> Result<(), String> {
    let mut output = BufWriter::new(
        File::create(path)
            .map_err(|error| format!("failed to create {}: {error}", path.display()))?,
    );
    let cross: u64 = rows.iter().map(|row| u64::from(row.cross_words)).sum();
    let cross_hot: u64 = rows.iter().map(|row| u64::from(row.cross_hot_words)).sum();
    let cross_fault: u64 = rows
        .iter()
        .map(|row| u64::from(row.cross_fault_words))
        .sum();
    let fex: u64 = rows.iter().map(|row| u64::from(row.fex_words)).sum();
    let longer = rows.iter().filter(|row| row.hot_delta() > 0).count();
    let equal = rows.iter().filter(|row| row.hot_delta() == 0).count();
    let shorter = rows.len().saturating_sub(longer + equal);
    writeln!(output, "units={}", rows.len())
        .and_then(|()| writeln!(output, "cross_body_words={cross}"))
        .and_then(|()| writeln!(output, "cross_hot_words={cross_hot}"))
        .and_then(|()| writeln!(output, "cross_fault_words={cross_fault}"))
        .and_then(|()| writeln!(output, "fex_body_words={fex}"))
        .and_then(|()| writeln!(output, "ratio={:.6}", cross as f64 / (fex.max(1) as f64)))
        .and_then(|()| {
            writeln!(
                output,
                "hot_ratio={:.6}",
                cross_hot as f64 / (fex.max(1) as f64)
            )
        })
        .and_then(|()| writeln!(output, "cross_longer={longer}"))
        .and_then(|()| writeln!(output, "equal={equal}"))
        .and_then(|()| writeln!(output, "cross_shorter={shorter}"))
        .map_err(|error| format!("failed to write {}: {error}", path.display()))?;
    output
        .flush()
        .map_err(|error| format!("failed to flush {}: {error}", path.display()))
}

fn write_assembly(path: &Path, rows: &[Row]) -> Result<(), String> {
    let mut output = BufWriter::new(
        File::create(path)
            .map_err(|error| format!("failed to create {}: {error}", path.display()))?,
    );
    for row in rows.iter().take(ASSEMBLY_REPORT_LIMIT) {
        writeln!(
            output,
            "======== {} unit={} rip={:#x} guest={} cross_hot={} cross_fault={} cross={} fex={} hot_delta={} delta={} source={}+{}",
            row.test,
            row.unit,
            row.guest_rip,
            row.guest_instructions,
            row.cross_hot_words,
            row.cross_fault_words,
            row.cross_words,
            row.fex_words,
            row.hot_delta(),
            row.delta(),
            row.image,
            row.file_offset
                .map_or_else(|| "?".to_owned(), |offset| format!("{offset:#x}")),
        )
        .map_err(|error| format!("failed to write {}: {error}", path.display()))?;
        writeln!(output, "---- cross86")
            .map_err(|error| format!("failed to write {}: {error}", path.display()))?;
        for (offset, instruction) in row.cross_assembly.iter().enumerate() {
            if offset == row.cross_hot_words as usize && row.cross_fault_words != 0 {
                writeln!(output, "---- cross86 fault-only atomic fallbacks")
                    .map_err(|error| format!("failed to write {}: {error}", path.display()))?;
            }
            writeln!(output, "{:04x}  {instruction}", offset * 4)
                .map_err(|error| format!("failed to write {}: {error}", path.display()))?;
        }
        writeln!(output, "---- FEX")
            .map_err(|error| format!("failed to write {}: {error}", path.display()))?;
        let mut offset = 0;
        for instruction in &row.fex_assembly {
            if instruction.starts_with("; block ") {
                writeln!(output, "{instruction}")
                    .map_err(|error| format!("failed to write {}: {error}", path.display()))?;
                continue;
            }
            writeln!(output, "{:04x}  {instruction}", offset * 4)
                .map_err(|error| format!("failed to write {}: {error}", path.display()))?;
            offset += 1;
        }
        writeln!(output).map_err(|error| format!("failed to write {}: {error}", path.display()))?;
    }
    output
        .flush()
        .map_err(|error| format!("failed to flush {}: {error}", path.display()))
}

fn write_block_assembly(path: &Path, rows: &[BlockRow]) -> Result<(), String> {
    let mut output = BufWriter::new(
        File::create(path)
            .map_err(|error| format!("failed to create {}: {error}", path.display()))?,
    );
    for row in rows.iter().take(ASSEMBLY_REPORT_LIMIT) {
        writeln!(
            output,
            "======== {} unit={} block={} guest={:#x}..{:#x} instructions={} cross={} fex={} delta={} source={}+{}",
            row.test,
            row.unit,
            row.block,
            row.guest_rip,
            row.guest_end,
            row.guest_instructions,
            row.cross_words,
            row.fex_words,
            row.delta(),
            row.image,
            row.file_offset
                .map_or_else(|| "?".to_owned(), |offset| format!("{offset:#x}")),
        )
        .map_err(|error| format!("failed to write {}: {error}", path.display()))?;
        writeln!(output, "---- x86")
            .map_err(|error| format!("failed to write {}: {error}", path.display()))?;
        for instruction in &row.x86_assembly {
            writeln!(output, "{instruction}")
                .map_err(|error| format!("failed to write {}: {error}", path.display()))?;
        }
        writeln!(output, "---- cross86")
            .map_err(|error| format!("failed to write {}: {error}", path.display()))?;
        for (offset, instruction) in row.cross_assembly.iter().enumerate() {
            writeln!(output, "{:04x}  {instruction}", offset * 4)
                .map_err(|error| format!("failed to write {}: {error}", path.display()))?;
        }
        writeln!(output, "---- FEX")
            .map_err(|error| format!("failed to write {}: {error}", path.display()))?;
        for (offset, instruction) in row.fex_assembly.iter().enumerate() {
            writeln!(output, "{:04x}  {instruction}", offset * 4)
                .map_err(|error| format!("failed to write {}: {error}", path.display()))?;
        }
        writeln!(output).map_err(|error| format!("failed to write {}: {error}", path.display()))?;
    }
    output
        .flush()
        .map_err(|error| format!("failed to flush {}: {error}", path.display()))
}

fn source_text(source: Option<&SourceLocation>) -> String {
    source
        .map(|source| String::from_utf8_lossy(&source.image).into_owned())
        .unwrap_or_default()
}

fn clean(text: &str) -> String {
    text.replace(['\t', '\n', '\r'], " ")
}

#[cfg(test)]
mod tests {
    use std::fs;

    use super::parse_results;

    #[test]
    fn parses_code_size_results() {
        let path =
            std::env::temp_dir().join(format!("cross86-exact-results-{}.json", std::process::id()));
        fs::write(
            &path,
            r#"{
  "u00000000-p1-s2": {
    "ExpectedInstructionCount": 2,
    "ExpectedArm64ASM": [
      "add x0, x0, #1",
      "b.eq #0x10"
    ]
  },
  "": ""
}"#,
        )
        .unwrap();
        let results = parse_results(&path).unwrap();
        fs::remove_file(path).unwrap();
        assert_eq!(
            results["u00000000-p1-s2"].instructions,
            ["add x0, x0, #1", "b.eq #0x10"]
        );
    }
}
