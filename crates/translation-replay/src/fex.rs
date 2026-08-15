use std::collections::BTreeMap;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use backend_aarch64::HostFeatures;
use iced_x86::{Decoder, DecoderOptions, FlowControl, Formatter, NasmFormatter};
use translation_trace::{BackendConfig, FrontendEvent, SourceLocation, TraceHeader, Unit};

const MAX_TEST_NAME: usize = 127;
const MAX_CODE_SIZE: usize = 512 * 1024 * 1024;

const FEATURE_SVE128: u64 = 1 << 0;
const FEATURE_SVE256: u64 = 1 << 1;
const FEATURE_CLZERO: u64 = 1 << 2;
const FEATURE_RNG: u64 = 1 << 3;
const FEATURE_FCMA: u64 = 1 << 4;
const FEATURE_CSSC: u64 = 1 << 5;
const FEATURE_AFP: u64 = 1 << 6;
const FEATURE_RPRES: u64 = 1 << 7;
const FEATURE_FLAGM: u64 = 1 << 8;
const FEATURE_FLAGM2: u64 = 1 << 9;
const FEATURE_CRYPTO: u64 = 1 << 10;
const FEATURE_AES256: u64 = 1 << 11;
const FEATURE_SVE_BITPERM: u64 = 1 << 12;
const FEATURE_TSO: u64 = 1 << 13;
const FEATURE_LRCPC: u64 = 1 << 14;
const FEATURE_LRCPC2: u64 = 1 << 15;
const FEATURE_FRINTTS: u64 = 1 << 16;
const CONTROLLED_FEATURES: u64 = (1 << 17) - 1;

#[derive(Copy, Clone, Debug, Default)]
pub struct ExportStats {
    pub units: u64,
    pub tests: u64,
    pub conflicting_code: u64,
    pub missing_entry: u64,
    pub oversized_code: u64,
}

pub struct Exporter {
    output: PathBuf,
    manifest: BufWriter<File>,
    tests: Vec<Test>,
    bitness: Option<u64>,
    features: Option<FeatureProfile>,
    stats: ExportStats,
}

struct Test {
    name: String,
    code: Arc<[u8]>,
    entry_offset: u32,
    guest_instructions: u64,
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
struct FeatureProfile {
    enabled: u64,
    disabled: u64,
}

struct CodeImage {
    origin: u64,
    bytes: Vec<u8>,
    present: Vec<bool>,
    gaps: usize,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Block {
    pub guest_rip: u64,
    pub guest_end: u64,
    pub instructions: u16,
    pub assembly: Vec<String>,
}

impl Exporter {
    pub fn create(output: &Path) -> Result<Self, String> {
        let manifest_path = output.with_extension("tsv");
        let mut manifest = BufWriter::new(File::create(&manifest_path).map_err(|error| {
            format!(
                "failed to create FEX test manifest {}: {error}",
                manifest_path.display()
            )
        })?);
        writeln!(
            manifest,
            "test\ttrace\tpid\tprogram\tunit\tunit_rip\tblock\tblock_rip\tguest_instructions\tcross_body_words\torigin\tentry_offset\tcode_bytes\tgaps\timage\tfile_offset"
        )
        .map_err(|error| format!("failed to write FEX test manifest: {error}"))?;
        Ok(Self {
            output: output.to_owned(),
            manifest,
            tests: Vec::new(),
            bitness: None,
            features: None,
            stats: ExportStats::default(),
        })
    }

    pub fn add(
        &mut self,
        trace: &Path,
        header: Option<&TraceHeader>,
        unit: &Unit,
    ) -> Result<(), String> {
        self.stats.units += 1;
        let bitness = u64::from(unit.request.guest_mode);
        match self.bitness {
            Some(expected) if expected != bitness => {
                return Err(format!(
                    "FEX test binary cannot mix {expected}-bit and {bitness}-bit units"
                ));
            }
            None => self.bitness = Some(bitness),
            Some(_) => {}
        }

        let features = feature_profile(unit.config);
        match self.features {
            Some(expected) if expected != features => {
                return Err(format!(
                    "FEX test binary cannot mix backend feature profiles: expected={expected:?} actual={features:?}"
                ));
            }
            None => self.features = Some(features),
            Some(_) => {}
        }

        let Some(image) = code_image(unit)? else {
            self.stats.conflicting_code += 1;
            return Ok(());
        };
        if image.bytes.len() > MAX_CODE_SIZE {
            self.stats.oversized_code += 1;
            return Ok(());
        }
        let blocks = blocks_from_image(unit, &image)?;
        if blocks.is_empty() {
            self.stats.missing_entry += 1;
            return Ok(());
        }

        let pid = header.map_or(0, |header| header.process_id);
        let body_words =
            (unit.metrics.epilogue_byte_offset / 4).saturating_sub(unit.metrics.body_word_offset);
        let source = unit.source.as_ref();
        let code: Arc<[u8]> = image.bytes.into();
        for (block_index, block) in blocks.iter().enumerate() {
            let test_index = self.tests.len();
            let name = test_name(test_index, header, unit, block_index);
            debug_assert!(name.len() <= MAX_TEST_NAME);
            let entry_offset = block
                .guest_rip
                .checked_sub(image.origin)
                .and_then(|offset| u32::try_from(offset).ok())
                .ok_or_else(|| {
                    format!(
                        "block entry is outside captured image: {:#x}",
                        block.guest_rip
                    )
                })?;
            let file_offset = source.and_then(|source| {
                block
                    .guest_rip
                    .checked_sub(unit.request.guest_rip)
                    .and_then(|delta| source.file_offset.checked_add(delta))
            });
            writeln!(
                self.manifest,
                "{}\t{}\t{}\t{}\t{}\t{:#x}\t{}\t{:#x}\t{}\t{}\t{:#x}\t{}\t{}\t{}\t{}\t{}",
                name,
                clean(&trace.display().to_string()),
                pid,
                clean(
                    &header
                        .map(|header| String::from_utf8_lossy(&header.program).into_owned())
                        .unwrap_or_default()
                ),
                unit.sequence,
                unit.request.guest_rip,
                block_index,
                block.guest_rip,
                block.instructions,
                body_words,
                image.origin,
                entry_offset,
                code.len(),
                image.gaps,
                clean(&source_text(source)),
                file_offset.map_or_else(String::new, |offset| format!("{offset:#x}")),
            )
            .map_err(|error| format!("failed to write FEX test manifest: {error}"))?;

            self.tests.push(Test {
                name,
                code: code.clone(),
                entry_offset,
                guest_instructions: u64::from(block.instructions),
            });
            self.stats.tests += 1;
        }
        Ok(())
    }

    pub fn finish(mut self) -> Result<ExportStats, String> {
        let bitness = self
            .bitness
            .ok_or_else(|| "no matching translation units to export".to_owned())?;
        let features = self
            .features
            .ok_or_else(|| "no backend feature profile to export".to_owned())?;
        let mut output = BufWriter::new(File::create(&self.output).map_err(|error| {
            format!(
                "failed to create FEX test binary {}: {error}",
                self.output.display()
            )
        })?);
        write_u64(&mut output, bitness)?;
        write_u64(&mut output, self.tests.len() as u64)?;
        write_u64(&mut output, features.enabled)?;
        write_u64(&mut output, features.disabled)?;
        write_u64(&mut output, 0)?;
        for test in &self.tests {
            write_name(&mut output, &test.name)?;
            write_i64(&mut output, -1)?;
            write_u64(&mut output, test.code.len() as u64)?;
            write_u64(&mut output, test.guest_instructions)?;
            write_u32(&mut output, test.entry_offset)?;
            output
                .write_all(&test.code)
                .map_err(|error| format!("failed to write FEX test code: {error}"))?;
        }
        output
            .flush()
            .map_err(|error| format!("failed to flush FEX test binary: {error}"))?;
        self.manifest
            .flush()
            .map_err(|error| format!("failed to flush FEX test manifest: {error}"))?;
        Ok(self.stats)
    }
}

fn code_image(unit: &Unit) -> Result<Option<CodeImage>, String> {
    let mut code = BTreeMap::new();
    for event in &unit.events {
        let FrontendEvent::CodeRead {
            guest_rip,
            result: Ok(bytes),
        } = event
        else {
            continue;
        };
        for (offset, &byte) in bytes.iter().enumerate() {
            let address = guest_rip
                .checked_add(offset as u64)
                .ok_or_else(|| "code-read address overflow".to_owned())?;
            if code.insert(address, byte).is_some_and(|old| old != byte) {
                return Ok(None);
            }
        }
    }
    let Some((&origin, _)) = code.first_key_value() else {
        return Ok(None);
    };
    let (&end, _) = code.last_key_value().expect("non-empty code map");
    let span = end
        .checked_sub(origin)
        .and_then(|span| span.checked_add(1))
        .and_then(|span| usize::try_from(span).ok())
        .ok_or_else(|| "captured code span is too large".to_owned())?;
    let entry_offset = unit.request.guest_rip.checked_sub(origin);
    if entry_offset.is_none_or(|offset| offset >= span as u64) {
        return Ok(None);
    }

    let mut bytes = vec![0xcc; span];
    let mut filled = vec![false; span];
    for (address, byte) in code {
        let offset = (address - origin) as usize;
        bytes[offset] = byte;
        filled[offset] = true;
    }
    let gaps = filled.iter().filter(|&&present| !present).count();
    Ok(Some(CodeImage {
        origin,
        bytes,
        present: filled,
        gaps,
    }))
}

pub fn unit_blocks(unit: &Unit) -> Result<Vec<Block>, String> {
    let Some(image) = code_image(unit)? else {
        return Err(format!(
            "unit {} has conflicting or incomplete code reads",
            unit.sequence
        ));
    };
    blocks_from_image(unit, &image)
}

fn blocks_from_image(unit: &Unit, image: &CodeImage) -> Result<Vec<Block>, String> {
    let mut anchors = unit
        .code_map
        .iter()
        .map(|mapping| mapping.guest_rip)
        .filter(|rip| decode(unit, image, *rip).is_ok())
        .collect::<std::collections::BTreeSet<_>>();
    for line in String::from_utf8_lossy(&unit.ir).lines() {
        let Some((_, source)) = line.rsplit_once("; 0x") else {
            continue;
        };
        if let Ok(rip) = u64::from_str_radix(source.trim(), 16)
            && decode(unit, image, rip).is_ok()
        {
            anchors.insert(rip);
        }
    }
    let target = usize::from(unit.metrics.guest_instructions);
    let mut blocks = Vec::new();
    let mut visited = std::collections::BTreeSet::new();
    let mut pending = std::collections::VecDeque::from([unit.request.guest_rip]);
    let mut fallback = std::collections::VecDeque::new();
    let mut anchor_iter = anchors.iter().copied();
    while visited.len() < target {
        let entry = pop_unvisited(&mut pending, &visited)
            .or_else(|| anchor_iter.find(|entry| !visited.contains(entry)))
            .or_else(|| pop_unvisited(&mut fallback, &visited));
        let Some(entry) = entry else {
            break;
        };
        let mut rip = entry;
        let mut instructions = 0_u16;
        let mut guest_end = entry;
        let mut assembly = Vec::new();
        while visited.len() < target && !visited.contains(&rip) {
            let Ok(instruction) = decode(unit, image, rip) else {
                break;
            };
            visited.insert(rip);
            instructions = instructions
                .checked_add(1)
                .ok_or_else(|| "basic block instruction count overflow".to_owned())?;
            let next = instruction.next_ip();
            guest_end = next;
            assembly.push(format_instruction(&instruction));
            match instruction.flow_control() {
                FlowControl::Next => rip = next,
                FlowControl::ConditionalBranch => {
                    enqueue_successor(&mut pending, &mut fallback, &anchors, unit, image, next);
                    enqueue_successor(
                        &mut pending,
                        &mut fallback,
                        &anchors,
                        unit,
                        image,
                        instruction.near_branch_target(),
                    );
                    break;
                }
                FlowControl::UnconditionalBranch => {
                    enqueue_successor(
                        &mut pending,
                        &mut fallback,
                        &anchors,
                        unit,
                        image,
                        instruction.near_branch_target(),
                    );
                    break;
                }
                FlowControl::Call => {
                    enqueue_successor(&mut pending, &mut fallback, &anchors, unit, image, next);
                    enqueue_successor(
                        &mut pending,
                        &mut fallback,
                        &anchors,
                        unit,
                        image,
                        instruction.near_branch_target(),
                    );
                    break;
                }
                FlowControl::IndirectCall => {
                    enqueue_successor(&mut pending, &mut fallback, &anchors, unit, image, next);
                    break;
                }
                FlowControl::IndirectBranch
                | FlowControl::Return
                | FlowControl::Interrupt
                | FlowControl::XbeginXabortXend
                | FlowControl::Exception => break,
            }
        }
        if instructions != 0 {
            blocks.push(Block {
                guest_rip: entry,
                guest_end,
                instructions,
                assembly,
            });
        }
    }
    if visited.len() != target {
        return Err(format!(
            "unit {} reconstructed {} of {} guest instructions from {} anchors",
            unit.sequence,
            visited.len(),
            target,
            anchors.len(),
        ));
    }
    Ok(blocks)
}

fn format_instruction(instruction: &iced_x86::Instruction) -> String {
    let mut formatter = NasmFormatter::new();
    let mut output = String::new();
    formatter.format(instruction, &mut output);
    output
}

fn pop_unvisited(
    pending: &mut std::collections::VecDeque<u64>,
    visited: &std::collections::BTreeSet<u64>,
) -> Option<u64> {
    while let Some(candidate) = pending.pop_front() {
        if !visited.contains(&candidate) {
            return Some(candidate);
        }
    }
    None
}

fn enqueue_successor(
    pending: &mut std::collections::VecDeque<u64>,
    fallback: &mut std::collections::VecDeque<u64>,
    anchors: &std::collections::BTreeSet<u64>,
    unit: &Unit,
    image: &CodeImage,
    rip: u64,
) {
    if anchors.contains(&rip) {
        pending.push_back(rip);
    } else if decode(unit, image, rip).is_ok() {
        fallback.push_back(rip);
    }
}

fn decode(unit: &Unit, image: &CodeImage, rip: u64) -> Result<iced_x86::Instruction, String> {
    let offset = rip
        .checked_sub(image.origin)
        .and_then(|offset| usize::try_from(offset).ok())
        .ok_or_else(|| format!("instruction {rip:#x} is outside captured image"))?;
    let end = offset.saturating_add(15).min(image.bytes.len());
    if !image.present.get(offset).copied().unwrap_or(false) {
        return Err(format!("instruction {rip:#x} was not captured"));
    }
    let bytes = image
        .bytes
        .get(offset..end)
        .ok_or_else(|| format!("instruction {rip:#x} is outside captured image"))?;
    let options = if unit.request.guest_mode == 64 {
        DecoderOptions::AMD
    } else {
        DecoderOptions::NONE
    };
    let mut decoder = Decoder::with_ip(u32::from(unit.request.guest_mode), bytes, rip, options);
    let instruction = decoder.decode();
    if instruction.is_invalid() || instruction.len() == 0 {
        return Err(format!("failed to decode traced instruction at {rip:#x}"));
    }
    if !image.present[offset..offset + instruction.len()]
        .iter()
        .all(|present| *present)
    {
        return Err(format!(
            "instruction {rip:#x} length={} crosses uncaptured code bytes={:02x?} present={:?}",
            instruction.len(),
            &image.bytes[offset..offset + instruction.len()],
            &image.present[offset..offset + instruction.len()],
        ));
    }
    Ok(instruction)
}

pub fn test_name(index: usize, header: Option<&TraceHeader>, unit: &Unit, block: usize) -> String {
    let pid = header.map_or(0, |header| header.process_id);
    format!("t{index:08}-p{pid}-u{}-b{block}", unit.sequence)
}

fn feature_profile(config: BackendConfig) -> FeatureProfile {
    let host = HostFeatures::from_bits_retain(config.host_features);
    let mut enabled = 0;
    map(&mut enabled, host, HostFeatures::SVE128, FEATURE_SVE128);
    map(&mut enabled, host, HostFeatures::SVE256, FEATURE_SVE256);
    map(&mut enabled, host, HostFeatures::CLZERO, FEATURE_CLZERO);
    map(&mut enabled, host, HostFeatures::NATIVE_RNG, FEATURE_RNG);
    map(&mut enabled, host, HostFeatures::FCMA, FEATURE_FCMA);
    map(&mut enabled, host, HostFeatures::CSSC, FEATURE_CSSC);
    map(&mut enabled, host, HostFeatures::AFP, FEATURE_AFP);
    map(&mut enabled, host, HostFeatures::RPRES, FEATURE_RPRES);
    map(&mut enabled, host, HostFeatures::FLAGM, FEATURE_FLAGM);
    map(&mut enabled, host, HostFeatures::FLAGM2, FEATURE_FLAGM2);
    if host.intersects(HostFeatures::AES | HostFeatures::PCLMULQDQ | HostFeatures::SHA) {
        enabled |= FEATURE_CRYPTO;
    }
    map(&mut enabled, host, HostFeatures::AES256, FEATURE_AES256);
    map(
        &mut enabled,
        host,
        HostFeatures::SVE_BITPERM,
        FEATURE_SVE_BITPERM,
    );
    if config.tso_mode != 2 {
        enabled |= FEATURE_TSO;
    }
    map(&mut enabled, host, HostFeatures::RCPC, FEATURE_LRCPC);
    map(&mut enabled, host, HostFeatures::RCPC2, FEATURE_LRCPC2);
    map(&mut enabled, host, HostFeatures::FRINTTS, FEATURE_FRINTTS);
    FeatureProfile {
        enabled,
        disabled: CONTROLLED_FEATURES & !enabled,
    }
}

fn map(enabled: &mut u64, host: HostFeatures, feature: HostFeatures, output: u64) {
    if host.contains(feature) {
        *enabled |= output;
    }
}

fn source_text(source: Option<&SourceLocation>) -> String {
    source
        .map(|source| String::from_utf8_lossy(&source.image).into_owned())
        .unwrap_or_default()
}

fn clean(text: &str) -> String {
    text.replace(['\t', '\n', '\r'], " ")
}

fn write_name(output: &mut impl Write, name: &str) -> Result<(), String> {
    if !name.is_ascii() || name.len() > MAX_TEST_NAME {
        return Err(format!("invalid FEX test name {name:?}"));
    }
    let mut bytes = [0_u8; 128];
    bytes[..name.len()].copy_from_slice(name.as_bytes());
    output
        .write_all(&bytes)
        .map_err(|error| format!("failed to write FEX test name: {error}"))
}

fn write_u32(output: &mut impl Write, value: u32) -> Result<(), String> {
    output
        .write_all(&value.to_le_bytes())
        .map_err(|error| format!("failed to write FEX test field: {error}"))
}

fn write_u64(output: &mut impl Write, value: u64) -> Result<(), String> {
    output
        .write_all(&value.to_le_bytes())
        .map_err(|error| format!("failed to write FEX test field: {error}"))
}

fn write_i64(output: &mut impl Write, value: i64) -> Result<(), String> {
    output
        .write_all(&value.to_le_bytes())
        .map_err(|error| format!("failed to write FEX test field: {error}"))
}

#[cfg(test)]
mod tests {
    use super::{code_image, unit_blocks};
    use translation_trace::{CodeMapping, CompileRequest, FrontendEvent, Unit, UnitMetrics};

    #[test]
    fn preserves_relative_layout_and_entry_offset() {
        let unit = Unit {
            request: CompileRequest {
                guest_rip: 0x1004,
                guest_mode: 64,
                ..CompileRequest::default()
            },
            metrics: UnitMetrics {
                guest_instructions: 2,
                ..UnitMetrics::default()
            },
            events: vec![
                FrontendEvent::CodeRead {
                    guest_rip: 0x1004,
                    result: Ok(vec![0x90, 0xc3]),
                },
                FrontendEvent::CodeRead {
                    guest_rip: 0x1000,
                    result: Ok(vec![0xeb, 0x02]),
                },
            ],
            ..Unit::default()
        };
        let image = code_image(&unit).unwrap().unwrap();
        assert_eq!(image.origin, 0x1000);
        assert_eq!(image.bytes, [0xeb, 0x02, 0xcc, 0xcc, 0x90, 0xc3]);
        assert_eq!(image.gaps, 2);
    }

    #[test]
    fn partitions_traced_control_flow_into_basic_blocks() {
        let unit = Unit {
            request: CompileRequest {
                guest_rip: 0x1000,
                guest_mode: 64,
                ..CompileRequest::default()
            },
            events: vec![FrontendEvent::CodeRead {
                guest_rip: 0x1000,
                result: Ok(vec![0x85, 0xc0, 0x74, 0x01, 0x90, 0xc3]),
            }],
            metrics: UnitMetrics {
                guest_instructions: 4,
                ..UnitMetrics::default()
            },
            code_map: [0x1000, 0x1002, 0x1004, 0x1005]
                .into_iter()
                .map(|guest_rip| CodeMapping {
                    guest_rip,
                    host_word: 0,
                })
                .collect(),
            ..Unit::default()
        };
        let blocks = unit_blocks(&unit).unwrap();
        assert_eq!(
            blocks
                .iter()
                .map(|block| (block.guest_rip, block.guest_end, block.instructions))
                .collect::<Vec<_>>(),
            [(0x1000, 0x1004, 2), (0x1004, 0x1006, 2),]
        );
    }

    #[test]
    fn rejects_conflicting_reads() {
        let unit = Unit {
            request: CompileRequest {
                guest_rip: 0x1000,
                guest_mode: 64,
                ..CompileRequest::default()
            },
            events: vec![
                FrontendEvent::CodeRead {
                    guest_rip: 0x1000,
                    result: Ok(vec![0x90]),
                },
                FrontendEvent::CodeRead {
                    guest_rip: 0x1000,
                    result: Ok(vec![0xcc]),
                },
            ],
            ..Unit::default()
        };
        assert!(code_image(&unit).unwrap().is_none());
    }
}
