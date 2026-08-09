use std::collections::{BTreeMap, HashMap};
use std::fs;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};

use translation_trace::Unit;

#[derive(Clone, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
struct GuestKey {
    image: String,
    offset: u64,
}

#[derive(Clone, Debug)]
struct IrRow {
    guest: Option<GuestKey>,
    text: String,
}

#[derive(Clone, Debug)]
struct HostSpan {
    guest: GuestKey,
    start_word: u32,
    end_word: u32,
    occurrence: bool,
}

#[derive(Clone, Debug)]
struct RecordedUnit {
    side: &'static str,
    id: String,
    entry: Option<GuestKey>,
    guest_instructions: u64,
    ir: Vec<IrRow>,
    spans: Vec<HostSpan>,
    words: Vec<u32>,
    body_ranges: Vec<(u32, u32)>,
    body_words: u64,
}

#[derive(Copy, Clone, Debug, Default)]
struct Totals {
    units: u64,
    guest_instructions: u64,
    ir_nodes: u64,
    body_words: u64,
    code_words: u64,
}

#[derive(Copy, Clone, Debug, Default)]
struct InstructionCost {
    occurrences: u64,
    ir_nodes: u64,
    host_words: u64,
}

pub(crate) struct Comparison {
    report: PathBuf,
    cross: Vec<RecordedUnit>,
    fex: Vec<RecordedUnit>,
}

impl Comparison {
    pub(crate) fn new(fex: &Path, report: &Path) -> Result<Self, String> {
        let fex = load_fex(fex)?;
        Ok(Self {
            report: report.to_path_buf(),
            cross: Vec::new(),
            fex,
        })
    }

    pub(crate) fn add_cross(&mut self, unit: &Unit) {
        self.cross.push(cross_unit(unit));
    }

    pub(crate) fn finish(self) -> Result<(), String> {
        if self.report.exists() {
            fs::remove_dir_all(&self.report).map_err(|error| {
                format!(
                    "failed to replace comparison report {}: {error}",
                    self.report.display()
                )
            })?;
        }
        fs::create_dir_all(&self.report).map_err(|error| {
            format!(
                "failed to create comparison report {}: {error}",
                self.report.display()
            )
        })?;

        write_units(&self.report.join("units.tsv"), &self.cross, &self.fex)?;
        write_blocks(&self.report.join("blocks.tsv"), &self.cross, &self.fex)?;
        write_ir(&self.report.join("ir.tsv"), &self.cross, &self.fex)?;
        write_ir_comparison(&self.report, &self.cross, &self.fex)?;
        write_code(&self.report.join("code.tsv"), &self.cross, &self.fex)?;
        write_instruction_costs(
            &self.report.join("instructions.tsv"),
            &self.cross,
            &self.fex,
        )?;
        write_body_images(&self.report, &self.cross, &self.fex)?;
        write_paired_body_images(&self.report, &self.cross, &self.fex)?;
        write_summary(&self.report.join("summary.txt"), &self.cross, &self.fex)?;
        Ok(())
    }
}

fn cross_unit(unit: &Unit) -> RecordedUnit {
    let entry = unit.source.as_ref().map(|source| GuestKey {
        image: normalize_image(&String::from_utf8_lossy(&source.image)),
        offset: source.file_offset,
    });
    let spans = entry
        .as_ref()
        .map_or_else(Vec::new, |entry| cross_spans(unit, entry));
    RecordedUnit {
        side: "cross86",
        id: unit.sequence.to_string(),
        entry: entry.clone(),
        guest_instructions: u64::from(unit.metrics.guest_instructions),
        ir: cross_ir(unit, entry.as_ref()),
        spans,
        words: unit.code_words.clone(),
        body_ranges: vec![(
            unit.metrics.body_word_offset,
            unit.metrics.epilogue_byte_offset / 4,
        )],
        body_words: u64::from(unit.metrics.epilogue_byte_offset / 4)
            .saturating_sub(u64::from(unit.metrics.body_word_offset)),
    }
}

fn cross_ir(unit: &Unit, entry: Option<&GuestKey>) -> Vec<IrRow> {
    let text = String::from_utf8_lossy(&unit.ir);
    let mut current_rip = Some(unit.request.guest_rip);
    let mut rows = Vec::new();
    for line in text.lines() {
        let line = line.trim();
        if line.is_empty()
            || line == "}"
            || line.starts_with("superblock ")
            || line.starts_with("entry ")
            || line.ends_with(':')
        {
            continue;
        }
        if let Some(source) = line.rsplit_once("; 0x") {
            current_rip = parse_hex(source.1.trim());
        }
        let is_node = line.starts_with('i')
            || line.starts_with("branch")
            || line.starts_with("jump")
            || line.starts_with("exit");
        if !is_node {
            continue;
        }
        rows.push(IrRow {
            guest: entry.and_then(|entry| {
                current_rip
                    .and_then(|rip| rip.checked_sub(unit.request.guest_rip))
                    .map(|delta| GuestKey {
                        image: entry.image.clone(),
                        offset: entry.offset.saturating_add(delta),
                    })
            }),
            text: line.to_owned(),
        });
    }
    rows
}

fn cross_spans(unit: &Unit, entry: &GuestKey) -> Vec<HostSpan> {
    let body_start = unit.metrics.body_word_offset;
    let body_end = unit.metrics.epilogue_byte_offset / 4;
    unit.code_map
        .iter()
        .enumerate()
        .filter_map(|(index, mapping)| {
            let start = mapping.host_word.max(body_start);
            let end = unit
                .code_map
                .get(index + 1)
                .map_or(body_end, |next| next.host_word)
                .min(body_end);
            let delta = mapping.guest_rip.checked_sub(unit.request.guest_rip)?;
            (start < end).then(|| HostSpan {
                guest: GuestKey {
                    image: entry.image.clone(),
                    offset: entry.offset.saturating_add(delta),
                },
                start_word: start,
                end_word: end,
                occurrence: true,
            })
        })
        .collect()
}

fn load_fex(directory: &Path) -> Result<Vec<RecordedUnit>, String> {
    let mut metadata = fs::read_dir(directory)
        .map_err(|error| format!("failed to read FEX dump {}: {error}", directory.display()))?
        .filter_map(Result::ok)
        .map(|entry| entry.path())
        .filter(|path| {
            path.extension()
                .is_some_and(|extension| extension == "meta")
        })
        .collect::<Vec<_>>();
    metadata.sort();
    metadata.iter().map(|path| parse_fex_unit(path)).collect()
}

fn parse_fex_unit(meta_path: &Path) -> Result<RecordedUnit, String> {
    let meta = fs::read_to_string(meta_path)
        .map_err(|error| format!("failed to read {}: {error}", meta_path.display()))?;
    let mut guest_start = 0_u64;
    let mut instructions = 0_u64;
    let mut map_file_offset = None;
    let mut map_path = None;
    let mut subblocks = Vec::new();
    let mut mappings = Vec::new();
    for line in meta.lines() {
        if let Some(value) = line.strip_prefix("guest_start=") {
            guest_start = required_hex(value, meta_path, "guest_start")?;
        } else if let Some(value) = line.strip_prefix("instructions=") {
            instructions = value.parse().map_err(|error| {
                format!("invalid instructions in {}: {error}", meta_path.display())
            })?;
        } else if let Some(value) = line.strip_prefix("map_file_offset=") {
            map_file_offset = Some(required_hex(value, meta_path, "map_file_offset")?);
        } else if let Some(value) = line.strip_prefix("map_path=") {
            map_path = Some(normalize_image(value));
        } else if let Some(values) = line.strip_prefix("subblock ") {
            let fields = fields(values);
            subblocks.push((
                required_field(&fields, "host_offset", meta_path)?,
                required_field(&fields, "host_size", meta_path)?,
            ));
        } else if let Some(values) = line.strip_prefix("guest_opcode ") {
            let fields = fields(values);
            mappings.push((
                required_field(&fields, "guest_offset", meta_path)?,
                required_field(&fields, "host_offset", meta_path)?,
            ));
        }
    }
    let entry = map_path
        .zip(map_file_offset)
        .map(|(image, offset)| GuestKey { image, offset });
    let stem = meta_path.with_extension("");
    let ir_path = stem.with_extension("ir");
    let bin_path = stem.with_extension("bin");
    let ir_text = fs::read_to_string(&ir_path)
        .map_err(|error| format!("failed to read {}: {error}", ir_path.display()))?;
    let bytes = fs::read(&bin_path)
        .map_err(|error| format!("failed to read {}: {error}", bin_path.display()))?;
    let words = bytes
        .chunks_exact(4)
        .map(|bytes| u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
        .collect::<Vec<_>>();
    let body_words = subblocks.iter().map(|(_, size)| size / 4).sum::<u64>();
    let body_ranges = subblocks
        .iter()
        .map(|(start, size)| {
            (
                u32::try_from(start / 4).unwrap_or(u32::MAX),
                u32::try_from(start.saturating_add(*size) / 4).unwrap_or(u32::MAX),
            )
        })
        .collect();
    let spans = entry
        .as_ref()
        .map_or_else(Vec::new, |entry| fex_spans(entry, &mappings, &subblocks));
    let id = stem
        .file_name()
        .map(|name| name.to_string_lossy().into_owned())
        .unwrap_or_else(|| format!("{guest_start:#x}"));
    Ok(RecordedUnit {
        side: "fex",
        id,
        entry: entry.clone(),
        guest_instructions: instructions,
        ir: fex_ir(&ir_text, entry.as_ref()),
        spans,
        words,
        body_ranges,
        body_words,
    })
}

fn fex_ir(text: &str, entry: Option<&GuestKey>) -> Vec<IrRow> {
    let mut current = entry.cloned();
    let mut rows = Vec::new();
    for line in text.lines() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        if let Some(position) = line.find("GuestOpcode #0x") {
            let value = &line[position + "GuestOpcode #0x".len()..];
            if let (Some(entry), Some(offset)) = (entry, parse_hex_digits(value)) {
                current = Some(GuestKey {
                    image: entry.image.clone(),
                    offset: entry.offset.saturating_add(offset),
                });
            }
        }
        if !line.contains('(') && !line.contains('%') {
            continue;
        }
        rows.push(IrRow {
            guest: current.clone(),
            text: line.to_owned(),
        });
    }
    rows
}

fn fex_spans(entry: &GuestKey, mappings: &[(u64, u64)], subblocks: &[(u64, u64)]) -> Vec<HostSpan> {
    let body_end = subblocks
        .iter()
        .map(|(start, size)| start.saturating_add(*size))
        .max()
        .unwrap_or(0);
    mappings
        .iter()
        .enumerate()
        .flat_map(|(index, (guest_offset, host_offset))| {
            let end = mappings.get(index + 1).map_or(body_end, |(_, next)| *next);
            let guest = GuestKey {
                image: entry.image.clone(),
                offset: entry.offset.saturating_add(*guest_offset),
            };
            let mut first = true;
            subblocks.iter().filter_map(move |(block_start, size)| {
                let start = (*host_offset).max(*block_start);
                let end = end.min(block_start.saturating_add(*size));
                if start >= end {
                    return None;
                }
                let occurrence = first;
                first = false;
                Some(HostSpan {
                    guest: guest.clone(),
                    start_word: u32::try_from(start / 4).unwrap_or(u32::MAX),
                    end_word: u32::try_from(end / 4).unwrap_or(u32::MAX),
                    occurrence,
                })
            })
        })
        .collect()
}

fn write_units(path: &Path, cross: &[RecordedUnit], fex: &[RecordedUnit]) -> Result<(), String> {
    let mut counts = HashMap::<(&str, GuestKey), usize>::new();
    for unit in cross.iter().chain(fex) {
        if let Some(entry) = &unit.entry {
            *counts.entry((unit.side, entry.clone())).or_default() += 1;
        }
    }
    let mut output = writer(path)?;
    writeln!(
        output,
        "side\tunit\timage\tfile_offset\tguest_instructions\tir_nodes\tbody_words\tcode_words\tother_side_units"
    )
    .map_err(write_error)?;
    for unit in cross.iter().chain(fex) {
        let other = if unit.side == "cross86" {
            "fex"
        } else {
            "cross86"
        };
        let matches = unit
            .entry
            .as_ref()
            .and_then(|entry| counts.get(&(other, entry.clone())))
            .copied()
            .unwrap_or(0);
        let (image, offset) = unit.entry.as_ref().map_or(("", String::new()), |entry| {
            (entry.image.as_str(), format!("{:#x}", entry.offset))
        });
        writeln!(
            output,
            "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
            unit.side,
            tsv(&unit.id),
            tsv(image),
            offset,
            unit.guest_instructions,
            unit.ir.len(),
            unit.body_words,
            unit.words.len(),
            matches,
        )
        .map_err(write_error)?;
    }
    Ok(())
}

fn write_blocks(path: &Path, cross: &[RecordedUnit], fex: &[RecordedUnit]) -> Result<(), String> {
    let cross = block_totals(cross);
    let fex = block_totals(fex);
    let mut keys = cross.keys().chain(fex.keys()).cloned().collect::<Vec<_>>();
    keys.sort();
    keys.dedup();
    let mut output = writer(path)?;
    writeln!(
        output,
        "image\tfile_offset\tcross_units\tfex_units\tcross_guest\tfex_guest\tcross_ir\tfex_ir\tcross_body\tfex_body\textra_body"
    )
    .map_err(write_error)?;
    for key in keys {
        let cross = cross.get(&key).copied().unwrap_or_default();
        let fex = fex.get(&key).copied().unwrap_or_default();
        writeln!(
            output,
            "{}\t{:#x}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
            tsv(&key.image),
            key.offset,
            cross.units,
            fex.units,
            cross.guest_instructions,
            fex.guest_instructions,
            cross.ir_nodes,
            fex.ir_nodes,
            cross.body_words,
            fex.body_words,
            i128::from(cross.body_words) - i128::from(fex.body_words),
        )
        .map_err(write_error)?;
    }
    Ok(())
}

fn write_ir(path: &Path, cross: &[RecordedUnit], fex: &[RecordedUnit]) -> Result<(), String> {
    let mut output = writer(path)?;
    writeln!(output, "side\tunit\timage\tfile_offset\tir").map_err(write_error)?;
    for unit in cross.iter().chain(fex) {
        for row in &unit.ir {
            let (image, offset) = row.guest.as_ref().map_or(("", String::new()), |guest| {
                (guest.image.as_str(), format!("{:#x}", guest.offset))
            });
            writeln!(
                output,
                "{}\t{}\t{}\t{}\t{}",
                unit.side,
                tsv(&unit.id),
                tsv(image),
                offset,
                tsv(&row.text),
            )
            .map_err(write_error)?;
        }
    }
    Ok(())
}

#[derive(Copy, Clone)]
struct IndexedIr<'a> {
    index: usize,
    row: &'a IrRow,
}

#[derive(Default)]
struct IrAlignment {
    matched: u64,
    cross_only: u64,
    fex_only: u64,
    cross_framework: u64,
    fex_framework: u64,
}

fn write_ir_comparison(
    directory: &Path,
    cross: &[RecordedUnit],
    fex: &[RecordedUnit],
) -> Result<(), String> {
    let cross = units_by_entry(cross);
    let fex = units_by_entry(fex);
    let mut entries = cross.keys().chain(fex.keys()).cloned().collect::<Vec<_>>();
    entries.sort();
    entries.dedup();

    let mut alignment = writer(&directory.join("ir-alignment.tsv"))?;
    let mut blocks = writer(&directory.join("ir-blocks.tsv"))?;
    let mut block_opcodes = writer(&directory.join("ir-block-opcodes.tsv"))?;
    let mut opcodes = BTreeMap::<(String, &'static str), u64>::new();
    let mut totals = IrAlignment::default();
    writeln!(
        alignment,
        "image\tfile_offset\tcross_unit\tfex_unit\tcross_index\tfex_index\tstatus\topcode\tcross_ir\tfex_ir"
    )
    .map_err(write_error)?;
    writeln!(
        blocks,
        "image\tfile_offset\tordinal\tcross_unit\tfex_unit\tcross_ir\tfex_ir\tmatched\tcross_only\tfex_only\tcross_framework\tfex_framework"
    )
    .map_err(write_error)?;
    writeln!(
        block_opcodes,
        "image\tfile_offset\tordinal\topcode\tcross86\tfex\tdelta"
    )
    .map_err(write_error)?;

    for entry in entries {
        let cross_units = cross.get(&entry).map(Vec::as_slice).unwrap_or_default();
        let fex_units = fex.get(&entry).map(Vec::as_slice).unwrap_or_default();
        let pair_count = cross_units.len().max(fex_units.len());
        for ordinal in 0..pair_count {
            let cross_unit = cross_units.get(ordinal).copied();
            let fex_unit = fex_units.get(ordinal).copied();
            let mut unit_opcodes = BTreeMap::new();
            let stats = align_unit_ir(
                &mut alignment,
                &entry,
                cross_unit,
                fex_unit,
                &mut unit_opcodes,
            )?;
            for ((opcode, side), count) in &unit_opcodes {
                *opcodes.entry((opcode.clone(), side)).or_default() += count;
            }
            let mut names = unit_opcodes
                .keys()
                .map(|(opcode, _)| opcode.clone())
                .collect::<Vec<_>>();
            names.sort();
            names.dedup();
            for opcode in names {
                let cross = unit_opcodes
                    .get(&(opcode.clone(), "cross86"))
                    .copied()
                    .unwrap_or(0);
                let fex = unit_opcodes
                    .get(&(opcode.clone(), "fex"))
                    .copied()
                    .unwrap_or(0);
                writeln!(
                    block_opcodes,
                    "{}\t{:#x}\t{}\t{}\t{}\t{}\t{}",
                    tsv(&entry.image),
                    entry.offset,
                    ordinal,
                    opcode,
                    cross,
                    fex,
                    i128::from(cross) - i128::from(fex),
                )
                .map_err(write_error)?;
            }
            let cross_ir = cross_unit.map_or(0, |unit| unit.ir.len());
            let fex_ir = fex_unit.map_or(0, |unit| unit.ir.len());
            debug_assert_eq!(
                cross_ir as u64,
                stats.matched + stats.cross_only,
                "every cross86 IR node must be accounted once"
            );
            debug_assert_eq!(
                fex_ir as u64,
                stats.matched + stats.fex_only,
                "every FEX IR node must be accounted once"
            );
            writeln!(
                blocks,
                "{}\t{:#x}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
                tsv(&entry.image),
                entry.offset,
                ordinal,
                cross_unit.map_or("", |unit| unit.id.as_str()),
                fex_unit.map_or("", |unit| unit.id.as_str()),
                cross_ir,
                fex_ir,
                stats.matched,
                stats.cross_only,
                stats.fex_only,
                stats.cross_framework,
                stats.fex_framework,
            )
            .map_err(write_error)?;
            totals.matched += stats.matched;
            totals.cross_only += stats.cross_only;
            totals.fex_only += stats.fex_only;
            totals.cross_framework += stats.cross_framework;
            totals.fex_framework += stats.fex_framework;
        }
    }

    let mut opcode_output = writer(&directory.join("ir-opcodes.tsv"))?;
    writeln!(opcode_output, "opcode\tcross86\tfex\tdelta").map_err(write_error)?;
    let mut names = opcodes
        .keys()
        .map(|(opcode, _)| opcode.clone())
        .collect::<Vec<_>>();
    names.sort();
    names.dedup();
    for opcode in names {
        let cross = opcodes
            .get(&(opcode.clone(), "cross86"))
            .copied()
            .unwrap_or(0);
        let fex = opcodes.get(&(opcode.clone(), "fex")).copied().unwrap_or(0);
        writeln!(
            opcode_output,
            "{}\t{}\t{}\t{}",
            opcode,
            cross,
            fex,
            i128::from(cross) - i128::from(fex)
        )
        .map_err(write_error)?;
    }

    let cross_nodes = totals.matched + totals.cross_only;
    let fex_nodes = totals.matched + totals.fex_only;
    let expected_cross = cross
        .values()
        .flatten()
        .map(|unit| unit.ir.len() as u64)
        .sum::<u64>();
    let expected_fex = fex
        .values()
        .flatten()
        .map(|unit| unit.ir.len() as u64)
        .sum::<u64>();
    if cross_nodes != expected_cross || fex_nodes != expected_fex {
        return Err(format!(
            "IR comparison lost nodes: cross86 {cross_nodes}/{expected_cross}, FEX {fex_nodes}/{expected_fex}"
        ));
    }
    let mut summary = writer(&directory.join("ir-summary.txt"))?;
    writeln!(
        summary,
        "cross86_nodes={} fex_nodes={} matched_pairs={} cross86_only={} fex_only={}",
        cross_nodes, fex_nodes, totals.matched, totals.cross_only, totals.fex_only
    )
    .map_err(write_error)?;
    writeln!(
        summary,
        "cross86_framework={} fex_framework={}",
        totals.cross_framework, totals.fex_framework
    )
    .map_err(write_error)?;
    Ok(())
}

fn units_by_entry(units: &[RecordedUnit]) -> BTreeMap<GuestKey, Vec<&RecordedUnit>> {
    let mut by_entry = BTreeMap::<GuestKey, Vec<&RecordedUnit>>::new();
    for unit in units {
        if let Some(entry) = &unit.entry {
            by_entry.entry(entry.clone()).or_default().push(unit);
        }
    }
    for units in by_entry.values_mut() {
        units.sort_by_key(|unit| (&unit.id, unit.guest_instructions));
    }
    by_entry
}

fn align_unit_ir(
    output: &mut impl Write,
    entry: &GuestKey,
    cross: Option<&RecordedUnit>,
    fex: Option<&RecordedUnit>,
    opcodes: &mut BTreeMap<(String, &'static str), u64>,
) -> Result<IrAlignment, String> {
    let cross_rows = ir_by_guest(cross);
    let fex_rows = ir_by_guest(fex);
    let mut guests = cross_rows
        .keys()
        .chain(fex_rows.keys())
        .cloned()
        .collect::<Vec<_>>();
    guests.sort();
    guests.dedup();

    let mut stats = IrAlignment::default();
    for guest in guests {
        let cross_rows = cross_rows
            .get(&guest)
            .map(Vec::as_slice)
            .unwrap_or_default();
        let fex_rows = fex_rows.get(&guest).map(Vec::as_slice).unwrap_or_default();
        for row in cross_rows {
            *opcodes
                .entry((ir_opcode("cross86", &row.row.text), "cross86"))
                .or_default() += 1;
        }
        for row in fex_rows {
            *opcodes
                .entry((ir_opcode("fex", &row.row.text), "fex"))
                .or_default() += 1;
        }
        align_ir_rows(output, entry, cross, fex, cross_rows, fex_rows, &mut stats)?;
    }
    Ok(stats)
}

fn ir_by_guest(unit: Option<&RecordedUnit>) -> BTreeMap<Option<GuestKey>, Vec<IndexedIr<'_>>> {
    let mut rows = BTreeMap::<Option<GuestKey>, Vec<IndexedIr<'_>>>::new();
    if let Some(unit) = unit {
        for (index, row) in unit.ir.iter().enumerate() {
            rows.entry(row.guest.clone())
                .or_default()
                .push(IndexedIr { index, row });
        }
    }
    rows
}

fn align_ir_rows(
    output: &mut impl Write,
    entry: &GuestKey,
    cross_unit: Option<&RecordedUnit>,
    fex_unit: Option<&RecordedUnit>,
    cross: &[IndexedIr<'_>],
    fex: &[IndexedIr<'_>],
    stats: &mut IrAlignment,
) -> Result<(), String> {
    let context = IrAlignmentContext {
        entry,
        cross_unit,
        fex_unit,
    };
    let columns = fex.len() + 1;
    let mut suffix = vec![0_u16; (cross.len() + 1).saturating_mul(columns)];
    for cross_index in (0..cross.len()).rev() {
        for fex_index in (0..fex.len()).rev() {
            let index = cross_index * columns + fex_index;
            suffix[index] = if ir_opcode("cross86", &cross[cross_index].row.text)
                == ir_opcode("fex", &fex[fex_index].row.text)
            {
                suffix[(cross_index + 1) * columns + fex_index + 1].saturating_add(1)
            } else {
                suffix[(cross_index + 1) * columns + fex_index]
                    .max(suffix[cross_index * columns + fex_index + 1])
            };
        }
    }

    let mut cross_index = 0;
    let mut fex_index = 0;
    while cross_index < cross.len() || fex_index < fex.len() {
        let cross_opcode = cross
            .get(cross_index)
            .map(|row| ir_opcode("cross86", &row.row.text));
        let fex_opcode = fex
            .get(fex_index)
            .map(|row| ir_opcode("fex", &row.row.text));
        if cross_opcode.is_some() && cross_opcode == fex_opcode {
            write_ir_alignment(
                output,
                context,
                Some(cross[cross_index]),
                Some(fex[fex_index]),
                "matched",
                cross_opcode.as_deref().unwrap_or_default(),
            )?;
            stats.matched += 1;
            cross_index += 1;
            fex_index += 1;
        } else if cross_index < cross.len()
            && (fex_index == fex.len()
                || suffix[(cross_index + 1) * columns + fex_index]
                    >= suffix[cross_index * columns + fex_index + 1])
        {
            let opcode = cross_opcode.unwrap_or_default();
            write_ir_alignment(
                output,
                context,
                Some(cross[cross_index]),
                None,
                ir_status("cross86", &opcode),
                &opcode,
            )?;
            stats.cross_only += 1;
            stats.cross_framework += u64::from(ir_framework("cross86", &opcode));
            cross_index += 1;
        } else {
            let opcode = fex_opcode.unwrap_or_default();
            write_ir_alignment(
                output,
                context,
                None,
                Some(fex[fex_index]),
                ir_status("fex", &opcode),
                &opcode,
            )?;
            stats.fex_only += 1;
            stats.fex_framework += u64::from(ir_framework("fex", &opcode));
            fex_index += 1;
        }
    }
    Ok(())
}

#[derive(Copy, Clone)]
struct IrAlignmentContext<'a> {
    entry: &'a GuestKey,
    cross_unit: Option<&'a RecordedUnit>,
    fex_unit: Option<&'a RecordedUnit>,
}

fn write_ir_alignment(
    output: &mut impl Write,
    context: IrAlignmentContext<'_>,
    cross: Option<IndexedIr<'_>>,
    fex: Option<IndexedIr<'_>>,
    status: &str,
    opcode: &str,
) -> Result<(), String> {
    writeln!(
        output,
        "{}\t{:#x}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
        tsv(&context.entry.image),
        context.entry.offset,
        context.cross_unit.map_or("", |unit| unit.id.as_str()),
        context.fex_unit.map_or("", |unit| unit.id.as_str()),
        cross.map_or(String::new(), |row| row.index.to_string()),
        fex.map_or(String::new(), |row| row.index.to_string()),
        status,
        opcode,
        cross.map_or("", |row| row.row.text.as_str()),
        fex.map_or("", |row| row.row.text.as_str()),
    )
    .map_err(write_error)
}

fn ir_status(side: &str, opcode: &str) -> &'static str {
    if ir_framework(side, opcode) {
        "framework"
    } else {
        match side {
            "cross86" => "cross86_only",
            "fex" => "fex_only",
            _ => unreachable!(),
        }
    }
}

fn ir_framework(side: &str, opcode: &str) -> bool {
    match side {
        "cross86" => opcode == "nop",
        "fex" => matches!(
            opcode,
            "irheader" | "codeblock" | "beginblock" | "endblock" | "guestopcode"
        ),
        _ => false,
    }
}

fn ir_opcode(side: &str, text: &str) -> String {
    let operation = if let Some((_, operation)) = text.rsplit_once(" = ") {
        operation
    } else if side == "cross86" {
        text.split_once(": ")
            .map_or(text, |(_, operation)| operation)
    } else {
        text.split_once(") ")
            .map_or(text, |(_, operation)| operation)
    };
    let operation = operation
        .split(|character: char| {
            character.is_ascii_whitespace() || matches!(character, '[' | '(' | ',' | ';')
        })
        .next()
        .unwrap_or(operation);
    let normalized = operation
        .chars()
        .filter(|character| character.is_ascii_alphanumeric())
        .flat_map(char::to_lowercase)
        .collect::<String>();
    match normalized.as_str() {
        "inlineconstant"
        | "constant"
        | "entrypointoffset"
        | "inlineentrypointoffset"
        | "immediate" => "constant".to_owned(),
        "branch" | "branchnzcv" | "branchcmp" | "branchbit" | "branchzero" | "condjump" => {
            "branch".to_owned()
        }
        "exit" | "exitfunction" => "exit".to_owned(),
        "readstate" => "readstate".to_owned(),
        "writestate" => "writestate".to_owned(),
        "shiftright" | "lshr" => "shift_right".to_owned(),
        "shiftleft" | "lshl" => "shift_left".to_owned(),
        "selectnzcv" | "nzcvselect" => "select_nzcv".to_owned(),
        _ => normalized,
    }
}

fn write_code(path: &Path, cross: &[RecordedUnit], fex: &[RecordedUnit]) -> Result<(), String> {
    let mut output = writer(path)?;
    writeln!(output, "side\tunit\thost_word\tword\timage\tfile_offset").map_err(write_error)?;
    for unit in cross.iter().chain(fex) {
        let mut span_index = 0;
        for (word_index, word) in unit.words.iter().copied().enumerate() {
            let word_index = u32::try_from(word_index).unwrap_or(u32::MAX);
            while unit
                .spans
                .get(span_index)
                .is_some_and(|span| span.end_word <= word_index)
            {
                span_index += 1;
            }
            let guest = unit.spans.get(span_index).and_then(|span| {
                (span.start_word <= word_index && word_index < span.end_word).then_some(&span.guest)
            });
            let (image, offset) = guest.map_or(("", String::new()), |guest| {
                (guest.image.as_str(), format!("{:#x}", guest.offset))
            });
            writeln!(
                output,
                "{}\t{}\t{}\t{:08x}\t{}\t{}",
                unit.side,
                tsv(&unit.id),
                word_index,
                word,
                tsv(image),
                offset,
            )
            .map_err(write_error)?;
        }
    }
    Ok(())
}

fn write_instruction_costs(
    path: &Path,
    cross: &[RecordedUnit],
    fex: &[RecordedUnit],
) -> Result<(), String> {
    let cross = instruction_costs(cross);
    let fex = instruction_costs(fex);
    let mut keys = cross.keys().chain(fex.keys()).cloned().collect::<Vec<_>>();
    keys.sort();
    keys.dedup();
    let mut output = writer(path)?;
    writeln!(
        output,
        "image\tfile_offset\tcross_occurrences\tfex_occurrences\tcross_ir\tfex_ir\tcross_words\tfex_words\textra_words"
    )
    .map_err(write_error)?;
    for key in keys {
        let cross = cross.get(&key).copied().unwrap_or_default();
        let fex = fex.get(&key).copied().unwrap_or_default();
        writeln!(
            output,
            "{}\t{:#x}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
            tsv(&key.image),
            key.offset,
            cross.occurrences,
            fex.occurrences,
            cross.ir_nodes,
            fex.ir_nodes,
            cross.host_words,
            fex.host_words,
            i128::from(cross.host_words) - i128::from(fex.host_words),
        )
        .map_err(write_error)?;
    }
    Ok(())
}

fn write_body_images(
    directory: &Path,
    cross: &[RecordedUnit],
    fex: &[RecordedUnit],
) -> Result<(), String> {
    write_body_image(&directory.join("cross86-body.bin"), cross)?;
    write_body_image(&directory.join("fex-body.bin"), fex)
}

fn write_paired_body_images(
    directory: &Path,
    cross: &[RecordedUnit],
    fex: &[RecordedUnit],
) -> Result<(), String> {
    let mut cross_by_entry = HashMap::<GuestKey, Vec<&RecordedUnit>>::new();
    for unit in cross {
        if let Some(entry) = &unit.entry {
            cross_by_entry.entry(entry.clone()).or_default().push(unit);
        }
    }
    let mut fex_by_entry = HashMap::<GuestKey, Vec<&RecordedUnit>>::new();
    for unit in fex {
        if let Some(entry) = &unit.entry {
            fex_by_entry.entry(entry.clone()).or_default().push(unit);
        }
    }
    let mut cross_pairs = Vec::new();
    let mut fex_pairs = Vec::new();
    for (entry, cross_units) in cross_by_entry {
        let Some(fex_units) = fex_by_entry.get(&entry) else {
            continue;
        };
        if cross_units.len() != 1
            || fex_units.len() != 1
            || cross_units[0].guest_instructions != fex_units[0].guest_instructions
        {
            continue;
        }
        cross_pairs.push(cross_units[0]);
        fex_pairs.push(fex_units[0]);
    }
    cross_pairs.sort_by_key(|unit| unit.entry.clone());
    fex_pairs.sort_by_key(|unit| unit.entry.clone());
    write_body_image_refs(&directory.join("paired-cross86-body.bin"), &cross_pairs)?;
    write_body_image_refs(&directory.join("paired-fex-body.bin"), &fex_pairs)
}

fn write_body_image(path: &Path, units: &[RecordedUnit]) -> Result<(), String> {
    write_body_image_refs(path, &units.iter().collect::<Vec<_>>())
}

fn write_body_image_refs(path: &Path, units: &[&RecordedUnit]) -> Result<(), String> {
    let mut output = writer(path)?;
    for unit in units {
        for &(start, end) in &unit.body_ranges {
            let start = usize::try_from(start).unwrap_or(usize::MAX);
            let end = usize::try_from(end)
                .unwrap_or(usize::MAX)
                .min(unit.words.len());
            let Some(words) = unit.words.get(start..end) else {
                continue;
            };
            for word in words {
                output.write_all(&word.to_le_bytes()).map_err(write_error)?;
            }
        }
    }
    Ok(())
}

fn block_totals(units: &[RecordedUnit]) -> BTreeMap<GuestKey, Totals> {
    let mut totals = BTreeMap::<GuestKey, Totals>::new();
    for unit in units {
        let Some(entry) = &unit.entry else {
            continue;
        };
        let totals = totals.entry(entry.clone()).or_default();
        totals.units += 1;
        totals.guest_instructions += unit.guest_instructions;
        totals.ir_nodes += unit.ir.len() as u64;
        totals.body_words += unit.body_words;
        totals.code_words += unit.words.len() as u64;
    }
    totals
}

fn instruction_costs(units: &[RecordedUnit]) -> BTreeMap<GuestKey, InstructionCost> {
    let mut costs = BTreeMap::<GuestKey, InstructionCost>::new();
    for unit in units {
        for row in &unit.ir {
            if let Some(guest) = &row.guest {
                costs.entry(guest.clone()).or_default().ir_nodes += 1;
            }
        }
        for span in &unit.spans {
            let cost = costs.entry(span.guest.clone()).or_default();
            cost.occurrences += u64::from(span.occurrence);
            cost.host_words += u64::from(span.end_word.saturating_sub(span.start_word));
        }
    }
    costs
}

fn write_summary(path: &Path, cross: &[RecordedUnit], fex: &[RecordedUnit]) -> Result<(), String> {
    let cross = totals(cross);
    let fex = totals(fex);
    let mut output = writer(path)?;
    writeln!(
        output,
        "side units guest_instructions ir_nodes body_words code_words"
    )
    .map_err(write_error)?;
    writeln!(
        output,
        "cross86 {} {} {} {} {}",
        cross.units, cross.guest_instructions, cross.ir_nodes, cross.body_words, cross.code_words
    )
    .map_err(write_error)?;
    writeln!(
        output,
        "fex {} {} {} {} {}",
        fex.units, fex.guest_instructions, fex.ir_nodes, fex.body_words, fex.code_words
    )
    .map_err(write_error)?;
    writeln!(
        output,
        "body_words_per_guest cross86={:.4} fex={:.4} ratio={:.4}",
        ratio(cross.body_words, cross.guest_instructions),
        ratio(fex.body_words, fex.guest_instructions),
        ratio(
            cross.body_words.saturating_mul(fex.guest_instructions),
            fex.body_words.saturating_mul(cross.guest_instructions)
        ),
    )
    .map_err(write_error)?;
    Ok(())
}

fn totals(units: &[RecordedUnit]) -> Totals {
    units.iter().fold(Totals::default(), |mut totals, unit| {
        totals.units += 1;
        totals.guest_instructions += unit.guest_instructions;
        totals.ir_nodes += unit.ir.len() as u64;
        totals.body_words += unit.body_words;
        totals.code_words += unit.words.len() as u64;
        totals
    })
}

fn fields(values: &str) -> HashMap<&str, u64> {
    values
        .split_ascii_whitespace()
        .filter_map(|field| {
            let (name, value) = field.split_once('=')?;
            parse_integer(value).map(|value| (name, value))
        })
        .collect()
}

fn required_field(fields: &HashMap<&str, u64>, name: &str, path: &Path) -> Result<u64, String> {
    fields
        .get(name)
        .copied()
        .ok_or_else(|| format!("missing {name} in {}", path.display()))
}

fn required_hex(value: &str, path: &Path, name: &str) -> Result<u64, String> {
    parse_hex(value).ok_or_else(|| format!("invalid {name} in {}: {value}", path.display()))
}

fn parse_integer(value: &str) -> Option<u64> {
    if value.trim().starts_with("0x") {
        parse_hex(value)
    } else {
        value.parse().ok()
    }
}

fn parse_hex(value: &str) -> Option<u64> {
    u64::from_str_radix(value.trim().trim_start_matches("0x"), 16).ok()
}

fn parse_hex_digits(value: &str) -> Option<u64> {
    let digits = value
        .bytes()
        .take_while(u8::is_ascii_hexdigit)
        .collect::<Vec<_>>();
    let digits = std::str::from_utf8(&digits).ok()?;
    u64::from_str_radix(digits, 16).ok()
}

fn normalize_image(path: &str) -> String {
    let path = path.trim().trim_end_matches(" (deleted)");
    if path
        .rsplit('/')
        .next()
        .is_some_and(|name| name.starts_with("ld-linux-"))
    {
        return path.rsplit('/').next().unwrap_or(path).to_owned();
    }
    path.to_owned()
}

fn writer(path: &Path) -> Result<BufWriter<fs::File>, String> {
    fs::File::create(path)
        .map(BufWriter::new)
        .map_err(|error| format!("failed to create {}: {error}", path.display()))
}

fn write_error(error: std::io::Error) -> String {
    format!("failed to write comparison report: {error}")
}

fn tsv(value: &str) -> String {
    value.replace(['\t', '\r', '\n'], " ")
}

fn ratio(numerator: u64, denominator: u64) -> f64 {
    if denominator == 0 {
        0.0
    } else {
        numerator as f64 / denominator as f64
    }
}
