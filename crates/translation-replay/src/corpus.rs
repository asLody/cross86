use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};

use crosscheck::generate;
use iced_x86::{Decoder, DecoderOptions, FlowControl, Instruction, OpKind, Register};
use rand::SeedableRng;
use rand::rngs::StdRng;
use runtime::frontend::GuestMode;
use translation_trace::{FrontendEvent, SourceLocation, TraceHeader, Unit};

const EXPORT_PROGRESS_UNIT_INTERVAL: u64 = 10_000;
const EXPORT_PROGRESS_WRITE_INTERVAL: usize = 1_000;

#[derive(Clone, Debug)]
struct Window {
    guest_mode: GuestMode,
    guest_rip: u64,
    instruction_count: usize,
    code: Vec<u8>,
}

#[derive(Clone, Debug, Default)]
pub struct CorpusStats {
    pub units: u64,
    pub duplicate_units: u64,
    pub conflicting_units: u64,
    pub candidate_windows: u64,
    pub duplicate_windows: u64,
    pub rejected_windows: u64,
    pub coverage_skipped_windows: u64,
    pub selected_windows: u64,
    pub semantic_features: u64,
    pub requests: u64,
}

#[derive(Clone, Debug)]
pub struct CorpusExportOptions {
    pub max_instructions: usize,
    pub variants: usize,
    pub allow_memory: bool,
    pub allow_control: bool,
    pub require_memory: bool,
    pub require_control: bool,
    pub seed: u64,
    pub limit: Option<usize>,
}

pub struct CorpusExporter {
    requests: PathBuf,
    manifest: BufWriter<File>,
    max_instructions: usize,
    variants: usize,
    allow_memory: bool,
    allow_control: bool,
    require_memory: bool,
    require_control: bool,
    seed: u64,
    limit: Option<usize>,
    unique_units: BTreeSet<UnitFingerprint>,
    unique: BTreeSet<(u8, Vec<u8>)>,
    selected: Vec<CorpusCandidate>,
    feature_counts: BTreeMap<SemanticFeature, u32>,
    stats: CorpusStats,
}

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
struct UnitFingerprint {
    mode: u8,
    hash: u128,
    bytes: u32,
    starts: u32,
}

#[derive(Clone, Debug)]
struct CorpusCandidate {
    trace: PathBuf,
    header: Option<TraceHeader>,
    unit_sequence: u64,
    unit_guest_rip: u64,
    source: Option<SourceLocation>,
    window: Window,
    program: generate::TraceGuidedProgram,
    features: Vec<SemanticFeature>,
}

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
enum SemanticFeature {
    Instruction {
        mode: u8,
        code: u32,
        shape: u32,
        immediate: u32,
        memory: u32,
    },
    Pair {
        mode: u8,
        first: u32,
        second: u32,
        shape: u64,
    },
    Triple {
        mode: u8,
        first: u32,
        second: u32,
        third: u32,
    },
}

impl CorpusExporter {
    pub fn create(root: &Path, options: CorpusExportOptions) -> Result<Self, String> {
        if options.max_instructions == 0 {
            return Err("--corpus-max-insts must be non-zero".to_owned());
        }
        if options.variants == 0 {
            return Err("--corpus-variants must be non-zero".to_owned());
        }
        if options.limit == Some(0) {
            return Err("--corpus-limit must be non-zero".to_owned());
        }
        if options.require_memory && !options.allow_memory {
            return Err("--corpus-require-memory requires --corpus-memory".to_owned());
        }
        if options.require_control && !options.allow_control {
            return Err("--corpus-require-control requires --corpus-control".to_owned());
        }
        fs::create_dir(root).map_err(|error| {
            format!(
                "failed to create new corpus directory {}: {error}",
                root.display()
            )
        })?;
        let requests = root.join("requests");
        fs::create_dir(&requests).map_err(|error| {
            format!(
                "failed to create corpus request directory {}: {error}",
                requests.display()
            )
        })?;
        let mut manifest = BufWriter::new(
            File::create(root.join("manifest.tsv"))
                .map_err(|error| format!("failed to create corpus manifest: {error}"))?,
        );
        writeln!(
            manifest,
            "request\ttrace\tpid\tprogram\tunit\tunit_rip\twindow_rip\tinstructions\tmemory\tcontrol\tundefined_flags_mask\tfault_undefined_flags_mask\tcode\tvariant\timage\tfile_offset"
        )
        .map_err(|error| format!("failed to write corpus manifest: {error}"))?;

        Ok(Self {
            requests,
            manifest,
            max_instructions: options.max_instructions,
            variants: options.variants,
            allow_memory: options.allow_memory,
            allow_control: options.allow_control,
            require_memory: options.require_memory,
            require_control: options.require_control,
            seed: options.seed,
            limit: options.limit,
            unique_units: BTreeSet::new(),
            unique: BTreeSet::new(),
            selected: Vec::new(),
            feature_counts: BTreeMap::new(),
            stats: CorpusStats::default(),
        })
    }

    pub fn add(
        &mut self,
        trace: &Path,
        header: Option<&TraceHeader>,
        unit: &Unit,
    ) -> Result<(), String> {
        self.stats.units += 1;
        self.report_scan_progress();
        let Some((guest_mode, bytes)) = unit_code(unit) else {
            self.stats.conflicting_units += 1;
            return Ok(());
        };
        let Some(fingerprint) = unit_fingerprint(unit, guest_mode, &bytes) else {
            self.stats.conflicting_units += 1;
            return Ok(());
        };
        if !self.unique_units.insert(fingerprint) {
            self.stats.duplicate_units += 1;
            return Ok(());
        }
        let windows = extract_windows(unit, guest_mode, &bytes, self.max_instructions);

        for window in windows {
            self.stats.candidate_windows += 1;
            let mode = mode_bits(window.guest_mode);
            if !self.unique.insert((mode, window.code.clone())) {
                self.stats.duplicate_windows += 1;
                continue;
            }
            let Some((program, features)) = self.classify_window(&window) else {
                self.unique.remove(&(mode, window.code));
                self.stats.rejected_windows += 1;
                continue;
            };
            self.select(CorpusCandidate {
                trace: trace.to_owned(),
                header: header.cloned(),
                unit_sequence: unit.sequence,
                unit_guest_rip: unit.request.guest_rip,
                source: unit.source.clone(),
                window,
                program,
                features,
            });
        }
        Ok(())
    }

    pub fn finish(mut self) -> Result<CorpusStats, String> {
        let selected = std::mem::take(&mut self.selected);
        self.stats.selected_windows = selected.len() as u64;
        self.stats.semantic_features = self.feature_counts.len() as u64;
        for (index, candidate) in selected.iter().enumerate() {
            if index % EXPORT_PROGRESS_WRITE_INTERVAL == 0 {
                eprintln!(
                    "corpus export: writing window {}/{} requests={}",
                    index,
                    selected.len(),
                    self.stats.requests
                );
            }
            self.write_candidate(candidate)?;
        }
        self.manifest
            .flush()
            .map_err(|error| format!("failed to flush corpus manifest: {error}"))?;
        Ok(self.stats)
    }

    fn report_scan_progress(&self) {
        if self.stats.units % EXPORT_PROGRESS_UNIT_INTERVAL != 0 {
            return;
        }
        eprintln!(
            "corpus export: units={} selected={} features={} candidates={} rejected={} skipped={}",
            self.stats.units,
            self.selected.len(),
            self.feature_counts.len(),
            self.stats.candidate_windows,
            self.stats.rejected_windows,
            self.stats.coverage_skipped_windows
        );
    }

    fn classify_window(
        &self,
        window: &Window,
    ) -> Option<(generate::TraceGuidedProgram, Vec<SemanticFeature>)> {
        let program = generate::trace_guided_program(
            window.guest_mode,
            &window.code,
            generate::TraceGuidedOptions {
                allow_memory: self.allow_memory,
                allow_control: self.allow_control,
                allow_unconstrained_memory: false,
            },
        )?;
        if (self.require_memory && !program.uses_memory())
            || (self.require_control && !program.has_control_flow())
        {
            return None;
        }
        let features = semantic_features(window.guest_mode, program.instructions());
        Some((program, features))
    }

    fn select(&mut self, candidate: CorpusCandidate) {
        let Some(limit) = self.limit else {
            self.add_if_buildable(candidate);
            return;
        };
        if self.selected.len() < limit {
            self.add_if_buildable(candidate);
            return;
        }

        let new_features = candidate
            .features
            .iter()
            .filter(|feature| !self.feature_counts.contains_key(feature))
            .count();
        if new_features == 0 {
            self.stats.coverage_skipped_windows += 1;
            return;
        }
        let Some((replace, lost_features)) = sampled_replacement_candidate(
            &self.selected,
            &self.feature_counts,
            window_hash(candidate.window.guest_mode, &candidate.window.code),
        ) else {
            self.stats.coverage_skipped_windows += 1;
            return;
        };
        if new_features <= lost_features {
            self.stats.coverage_skipped_windows += 1;
            return;
        }
        if !self.is_buildable(&candidate) {
            self.stats.rejected_windows += 1;
            return;
        }

        let removed = self.selected.swap_remove(replace);
        self.remove_features(&removed.features);
        self.add_selected(candidate);
    }

    fn add_if_buildable(&mut self, candidate: CorpusCandidate) {
        if self.is_buildable(&candidate) {
            self.add_selected(candidate);
        } else {
            self.stats.rejected_windows += 1;
        }
    }

    fn is_buildable(&self, candidate: &CorpusCandidate) -> bool {
        let hash = window_hash(candidate.window.guest_mode, &candidate.window.code);
        let mut rng = StdRng::seed_from_u64(self.seed ^ hash);
        (0..self.variants).all(|variant| {
            generate::build_trace_guided_case_variant(&mut rng, &candidate.program, variant)
                .is_some()
        })
    }

    fn add_selected(&mut self, candidate: CorpusCandidate) {
        for &feature in &candidate.features {
            *self.feature_counts.entry(feature).or_default() += 1;
        }
        self.selected.push(candidate);
    }

    fn remove_features(&mut self, features: &[SemanticFeature]) {
        for feature in features {
            let remove = {
                let count = self
                    .feature_counts
                    .get_mut(feature)
                    .expect("selected feature must be counted");
                *count -= 1;
                *count == 0
            };
            if remove {
                self.feature_counts.remove(feature);
            }
        }
    }

    fn write_candidate(&mut self, candidate: &CorpusCandidate) -> Result<(), String> {
        let window = &candidate.window;
        let hash = window_hash(window.guest_mode, &window.code);
        let mut rng = StdRng::seed_from_u64(self.seed ^ hash);
        let mut cases = Vec::with_capacity(self.variants);
        for variant in 0..self.variants {
            let case = generate::build_trace_guided_case_variant(
                &mut rng,
                &candidate.program,
                variant,
            )
            .ok_or_else(|| {
                format!(
                    "selected corpus window became unrepresentable for variant {variant}: {}",
                    hex(&window.code)
                )
            })?;
            let has_memory = case.request.mem_len != 0;
            let has_control = has_control_flow(&case.instructions);
            cases.push((variant, case, has_memory, has_control));
        }

        for (variant, case, has_memory, has_control) in cases {
            let request_id = self.stats.requests;
            let name = format!("case-{request_id:08}-v{variant:02}.bin");
            let relative = Path::new("requests").join(&name);
            let path = self.requests.join(name);
            let mut file = BufWriter::new(File::create(&path).map_err(|error| {
                format!(
                    "failed to create corpus request {}: {error}",
                    path.display()
                )
            })?);
            case.request.write_to(&mut file).map_err(|error| {
                format!("failed to write corpus request {}: {error}", path.display())
            })?;
            file.flush().map_err(|error| {
                format!("failed to flush corpus request {}: {error}", path.display())
            })?;

            let source_offset = candidate.source.as_ref().map(|source| {
                source.file_offset + window.guest_rip.saturating_sub(candidate.unit_guest_rip)
            });
            writeln!(
                self.manifest,
                "{}\t{}\t{}\t{}\t{}\t{:#x}\t{:#x}\t{}\t{}\t{}\t{:#x}\t{:#x}\t{}\t{}\t{}\t{}",
                clean(&relative.display().to_string()),
                clean(&candidate.trace.display().to_string()),
                candidate
                    .header
                    .as_ref()
                    .map_or(0, |header| header.process_id),
                clean(
                    &candidate
                        .header
                        .as_ref()
                        .map(|header| String::from_utf8_lossy(&header.program).into_owned())
                        .unwrap_or_default()
                ),
                candidate.unit_sequence,
                candidate.unit_guest_rip,
                window.guest_rip,
                window.instruction_count,
                has_memory,
                has_control,
                case.undefined_flags_mask,
                case.fault_undefined_flags_mask,
                hex(&window.code),
                variant,
                clean(
                    &candidate
                        .source
                        .as_ref()
                        .map(|source| String::from_utf8_lossy(&source.image).into_owned())
                        .unwrap_or_default()
                ),
                source_offset.map_or_else(String::new, |offset| format!("{offset:#x}")),
            )
            .map_err(|error| format!("failed to write corpus manifest: {error}"))?;
            self.stats.requests += 1;
        }
        Ok(())
    }
}

fn replacement_candidate(
    selected: &[CorpusCandidate],
    counts: &BTreeMap<SemanticFeature, u32>,
) -> Option<(usize, usize)> {
    selected
        .iter()
        .enumerate()
        .map(|(index, candidate)| {
            let unique = candidate
                .features
                .iter()
                .filter(|feature| counts.get(feature) == Some(&1))
                .count();
            (index, unique)
        })
        .min_by_key(|&(index, unique)| (unique, index))
}

fn sampled_replacement_candidate(
    selected: &[CorpusCandidate],
    counts: &BTreeMap<SemanticFeature, u32>,
    mut state: u64,
) -> Option<(usize, usize)> {
    const SAMPLES: usize = 64;
    if selected.len() <= SAMPLES {
        return replacement_candidate(selected, counts);
    }

    let mut sampled = [usize::MAX; SAMPLES];
    let mut count = 0;
    let mut attempts = 0;
    while count < SAMPLES && attempts < SAMPLES * 4 {
        attempts += 1;
        state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut mixed = state;
        mixed = (mixed ^ (mixed >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        mixed = (mixed ^ (mixed >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        mixed ^= mixed >> 31;
        let index = mixed as usize % selected.len();
        if sampled[..count].contains(&index) {
            continue;
        }
        sampled[count] = index;
        count += 1;
    }
    if count < SAMPLES {
        for index in 0..selected.len() {
            if !sampled[..count].contains(&index) {
                sampled[count] = index;
                count += 1;
                if count == SAMPLES {
                    break;
                }
            }
        }
    }

    sampled
        .into_iter()
        .map(|index| {
            let unique = selected[index]
                .features
                .iter()
                .filter(|feature| counts.get(feature) == Some(&1))
                .count();
            (index, unique)
        })
        .min_by_key(|&(index, unique)| (unique, index))
}

fn semantic_features(guest_mode: GuestMode, instructions: &[Instruction]) -> Vec<SemanticFeature> {
    let mode = mode_bits(guest_mode);
    let mut features = BTreeSet::new();
    for instruction in instructions {
        features.insert(SemanticFeature::Instruction {
            mode,
            code: instruction.code() as u32,
            shape: instruction_shape(instruction),
            immediate: immediate_signature(instruction),
            memory: memory_signature(instruction),
        });
    }
    for pair in instructions.windows(2) {
        features.insert(SemanticFeature::Pair {
            mode,
            first: pair[0].code() as u32,
            second: pair[1].code() as u32,
            shape: pair_shape(&pair[0], &pair[1]),
        });
    }
    for triple in instructions.windows(3) {
        features.insert(SemanticFeature::Triple {
            mode,
            first: triple[0].code() as u32,
            second: triple[1].code() as u32,
            third: triple[2].code() as u32,
        });
    }
    features.into_iter().collect()
}

fn instruction_shape(instruction: &Instruction) -> u32 {
    let mut shape = u32::from(instruction.has_lock_prefix())
        | (u32::from(instruction.has_rep_prefix()) << 1)
        | (u32::from(instruction.has_repne_prefix()) << 2);
    let registers = operand_registers(instruction);

    let mut bit = 3;
    for lhs in 0..registers.len() {
        for rhs in (lhs + 1)..registers.len() {
            let lhs = registers[lhs];
            let rhs = registers[rhs];
            if lhs != Register::None && lhs == rhs {
                shape |= 1 << bit;
            }
            bit += 1;
        }
    }

    let base = instruction.memory_base().full_register();
    let index = instruction.memory_index().full_register();
    for register in registers {
        if register != Register::None && register == base {
            shape |= 1 << bit;
        }
        bit += 1;
        if register != Register::None && register == index {
            shape |= 1 << bit;
        }
        bit += 1;
    }
    if base != Register::None && base == index {
        shape |= 1 << bit;
    }
    shape
}

const MAX_TRACKED_OPERANDS: usize = 5;

fn operand_registers(instruction: &Instruction) -> [Register; MAX_TRACKED_OPERANDS] {
    let mut registers = [Register::None; MAX_TRACKED_OPERANDS];
    for operand in 0..instruction.op_count().min(MAX_TRACKED_OPERANDS as u32) {
        if instruction.op_kind(operand) == OpKind::Register {
            registers[operand as usize] = instruction.op_register(operand).full_register();
        }
    }
    registers
}

fn immediate_signature(instruction: &Instruction) -> u32 {
    let mut signature = 0;
    let mut slot = 0;
    for operand in 0..instruction.op_count() {
        let kind = instruction.op_kind(operand);
        let Some(bits) = immediate_bits(kind) else {
            continue;
        };
        let class = immediate_class(bits, instruction.immediate(operand));
        signature |= u32::from(class) << (slot * 16);
        slot += 1;
        if slot == 2 {
            break;
        }
    }
    signature
}

const fn immediate_bits(kind: OpKind) -> Option<u32> {
    match kind {
        OpKind::Immediate8
        | OpKind::Immediate8_2nd
        | OpKind::Immediate8to16
        | OpKind::Immediate8to32
        | OpKind::Immediate8to64 => Some(8),
        OpKind::Immediate16 => Some(16),
        OpKind::Immediate32 | OpKind::Immediate32to64 => Some(32),
        OpKind::Immediate64 => Some(64),
        _ => None,
    }
}

fn immediate_class(bits: u32, value: u64) -> u16 {
    let value = if bits == 64 {
        value
    } else {
        value & ((1_u64 << bits) - 1)
    };
    if bits == 8 {
        return 0x100 | value as u16;
    }
    let mask = if bits == 64 {
        u64::MAX
    } else {
        (1_u64 << bits) - 1
    };
    if value == 0 {
        return 1;
    }
    if value == 1 {
        return 2;
    }
    if value == mask {
        return 3;
    }
    if value.is_power_of_two() {
        return 0x10 + value.trailing_zeros() as u16;
    }
    if value
        .checked_add(1)
        .is_some_and(|next| next.is_power_of_two())
    {
        return 0x50 + value.count_ones() as u16;
    }

    let signed = sign_extend(value, bits);
    if (-128..=127).contains(&signed) {
        return 0x100 + (signed + 128) as u16;
    }

    let negative = u16::from(value & (1_u64 << (bits - 1)) != 0);
    let significant = (64 - value.leading_zeros()).min(63) as u16;
    let trailing = value.trailing_zeros().min(15) as u16;
    0x400 | (negative << 11) | (significant << 5) | (trailing << 1) | value as u16 & 1
}

fn sign_extend(value: u64, bits: u32) -> i64 {
    let shift = 64 - bits;
    ((value << shift) as i64) >> shift
}

fn memory_signature(instruction: &Instruction) -> u32 {
    if !(0..instruction.op_count()).any(|operand| is_memory(instruction.op_kind(operand))) {
        return 0;
    }
    let displacement_size = match instruction.memory_displ_size() {
        0 => 0,
        1 => 1,
        2 => 2,
        4 => 3,
        8 => 4,
        _ => 7,
    };
    let scale = instruction.memory_index_scale().trailing_zeros().min(3);
    1 << 31
        | (instruction.memory_displacement64() as u32 & 0xfff)
        | (displacement_size << 12)
        | (register_class(instruction.memory_base()) << 15)
        | (register_class(instruction.memory_index()) << 18)
        | (scale << 21)
        | (u32::from(instruction.segment_prefix() != Register::None) << 23)
        | (u32::from(instruction.is_broadcast()) << 24)
}

const fn is_memory(kind: OpKind) -> bool {
    matches!(
        kind,
        OpKind::MemorySegSI
            | OpKind::MemorySegESI
            | OpKind::MemorySegRSI
            | OpKind::MemorySegDI
            | OpKind::MemorySegEDI
            | OpKind::MemorySegRDI
            | OpKind::MemoryESDI
            | OpKind::MemoryESEDI
            | OpKind::MemoryESRDI
            | OpKind::Memory
    )
}

fn register_class(register: Register) -> u32 {
    match register.full_register() {
        Register::None => 0,
        Register::EIP | Register::RIP => 1,
        Register::RSP => 2,
        Register::RBP => 3,
        _ => 4,
    }
}

fn pair_shape(first: &Instruction, second: &Instruction) -> u64 {
    let first_registers = operand_registers(first);
    let second_registers = operand_registers(second);
    let first_address = [
        first.memory_base().full_register(),
        first.memory_index().full_register(),
    ];
    let second_address = [
        second.memory_base().full_register(),
        second.memory_index().full_register(),
    ];
    let mut shape = 0;
    let mut bit = 0;
    for first in first_registers {
        for second in second_registers {
            shape |= u64::from(same_register(first, second)) << bit;
            bit += 1;
        }
    }
    for register in first_registers {
        for address in second_address {
            shape |= u64::from(same_register(register, address)) << bit;
            bit += 1;
        }
    }
    for register in second_registers {
        for address in first_address {
            shape |= u64::from(same_register(register, address)) << bit;
            bit += 1;
        }
    }
    for first in first_address {
        for second in second_address {
            shape |= u64::from(same_register(first, second)) << bit;
            bit += 1;
        }
    }
    shape
}

fn same_register(first: Register, second: Register) -> bool {
    first != Register::None && first == second
}

fn has_control_flow(instructions: &[Instruction]) -> bool {
    instructions
        .iter()
        .any(|instruction| instruction.flow_control() != FlowControl::Next)
}

fn unit_code(unit: &Unit) -> Option<(GuestMode, BTreeMap<u64, u8>)> {
    let guest_mode = match unit.request.guest_mode {
        32 => GuestMode::X86,
        64 => GuestMode::X86_64,
        _ => return None,
    };
    Some((guest_mode, code_bytes(unit)?))
}

fn extract_windows(
    unit: &Unit,
    guest_mode: GuestMode,
    bytes: &BTreeMap<u64, u8>,
    max_instructions: usize,
) -> Vec<Window> {
    let starts = unit
        .code_map
        .iter()
        .map(|mapping| mapping.guest_rip)
        .collect::<BTreeSet<_>>();
    let mut windows = Vec::new();

    for &start in &starts {
        let mut rip = start;
        let mut code = Vec::new();
        let mut prefixes = Vec::new();
        for count in 1..=max_instructions {
            if !starts.contains(&rip) {
                break;
            }
            let available = contiguous_bytes(bytes, rip, 15);
            let mut decoder = Decoder::with_ip(
                u32::from(mode_bits(guest_mode)),
                &available,
                rip,
                decoder_options(guest_mode),
            );
            let instruction = decoder.decode();
            if instruction.is_invalid() || instruction.len() == 0 {
                break;
            }
            let length = instruction.len();
            if available.len() < length {
                break;
            }
            code.extend_from_slice(&available[..length]);
            prefixes.push((count, code.clone()));
            let Some(next) = rip.checked_add(length as u64) else {
                break;
            };
            rip = next;
        }

        let longest = prefixes.last().map(|(count, _)| *count);
        for (count, code) in prefixes {
            if count.is_power_of_two() || Some(count) == longest {
                windows.push(Window {
                    guest_mode,
                    guest_rip: start,
                    instruction_count: count,
                    code,
                });
            }
        }
    }
    windows
}

fn code_bytes(unit: &Unit) -> Option<BTreeMap<u64, u8>> {
    let mut bytes = BTreeMap::new();
    for event in &unit.events {
        let FrontendEvent::CodeRead {
            guest_rip,
            result: Ok(read),
        } = event
        else {
            continue;
        };
        for (offset, &byte) in read.iter().enumerate() {
            let address = guest_rip.checked_add(offset as u64)?;
            if bytes.insert(address, byte).is_some_and(|old| old != byte) {
                return None;
            }
        }
    }
    Some(bytes)
}

fn unit_fingerprint(
    unit: &Unit,
    guest_mode: GuestMode,
    bytes: &BTreeMap<u64, u8>,
) -> Option<UnitFingerprint> {
    let origin = bytes
        .first_key_value()
        .map(|(&address, _)| address)
        .into_iter()
        .chain(unit.code_map.iter().map(|mapping| mapping.guest_rip))
        .min()?;
    let mut first = 0xcbf2_9ce4_8422_2325_u64;
    let mut second = 0x9e37_79b9_7f4a_7c15_u64;
    let mut mix = |tag: u8, offset: u64, value: u8| {
        for byte in std::iter::once(tag)
            .chain(offset.to_le_bytes())
            .chain(std::iter::once(value))
        {
            first ^= u64::from(byte);
            first = first.wrapping_mul(0x0000_0100_0000_01b3);
            second ^= u64::from(byte).wrapping_add(0x9e);
            second = second.rotate_left(11).wrapping_mul(0x9e37_79b1_85eb_ca87);
        }
    };
    for (&address, &byte) in bytes {
        mix(0, address.checked_sub(origin)?, byte);
    }
    for mapping in &unit.code_map {
        mix(1, mapping.guest_rip.checked_sub(origin)?, 0);
    }
    Some(UnitFingerprint {
        mode: mode_bits(guest_mode),
        hash: (u128::from(first) << 64) | u128::from(second),
        bytes: u32::try_from(bytes.len()).ok()?,
        starts: u32::try_from(unit.code_map.len()).ok()?,
    })
}

fn contiguous_bytes(bytes: &BTreeMap<u64, u8>, start: u64, limit: usize) -> Vec<u8> {
    (0..limit)
        .map_while(|offset| bytes.get(&start.checked_add(offset as u64)?).copied())
        .collect()
}

const fn decoder_options(guest_mode: GuestMode) -> u32 {
    match guest_mode {
        GuestMode::X86 => DecoderOptions::NONE,
        GuestMode::X86_64 => DecoderOptions::AMD,
    }
}

const fn mode_bits(guest_mode: GuestMode) -> u8 {
    match guest_mode {
        GuestMode::X86 => 32,
        GuestMode::X86_64 => 64,
    }
}

fn window_hash(guest_mode: GuestMode, code: &[u8]) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325_u64;
    for byte in std::iter::once(mode_bits(guest_mode)).chain(code.iter().copied()) {
        hash ^= u64::from(byte);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}

fn clean(value: &str) -> String {
    value.replace(['\t', '\n', '\r'], " ")
}

fn hex(bytes: &[u8]) -> String {
    use std::fmt::Write as _;

    let mut text = String::with_capacity(bytes.len() * 2);
    for byte in bytes {
        let _ = write!(text, "{byte:02x}");
    }
    text
}

#[cfg(test)]
mod tests {
    use super::*;
    use translation_trace::{CodeMapping, CompileRequest};

    fn decode(code: &[u8]) -> Vec<Instruction> {
        let mut decoder = Decoder::new(64, code, DecoderOptions::AMD);
        let mut instructions = Vec::new();
        while decoder.can_decode() {
            instructions.push(decoder.decode());
        }
        instructions
    }

    fn feature(code: u32) -> SemanticFeature {
        SemanticFeature::Instruction {
            mode: 64,
            code,
            shape: 0,
            immediate: 0,
            memory: 0,
        }
    }

    fn candidate(features: Vec<SemanticFeature>) -> CorpusCandidate {
        CorpusCandidate {
            trace: PathBuf::new(),
            header: None,
            unit_sequence: 0,
            unit_guest_rip: 0,
            source: None,
            window: Window {
                guest_mode: GuestMode::X86_64,
                guest_rip: 0,
                instruction_count: 0,
                code: Vec::new(),
            },
            program: generate::trace_guided_program(
                GuestMode::X86_64,
                &[0x90],
                generate::TraceGuidedOptions::default(),
            )
            .expect("nop trace program"),
            features,
        }
    }

    fn unit(code: &[u8], starts: &[usize]) -> Unit {
        unit_at(0x1000, code, starts)
    }

    fn unit_at(base: u64, code: &[u8], starts: &[usize]) -> Unit {
        Unit {
            request: CompileRequest {
                guest_rip: base,
                guest_mode: 64,
                ..CompileRequest::default()
            },
            code_map: starts
                .iter()
                .map(|&offset| CodeMapping {
                    guest_rip: base + offset as u64,
                    host_word: offset as u32,
                })
                .collect(),
            events: vec![FrontendEvent::CodeRead {
                guest_rip: base,
                result: Ok(code.to_vec()),
            }],
            ..Unit::default()
        }
    }

    #[test]
    fn extracts_power_of_two_and_longest_prefixes() {
        let unit = unit(
            &[
                0x48, 0x31, 0xd8, // xor rax, rbx
                0x48, 0x01, 0xc8, // add rax, rcx
                0x48, 0x29, 0xd0, // sub rax, rdx
            ],
            &[0, 3, 6],
        );
        let (mode, bytes) = unit_code(&unit).expect("consistent code reads");
        let windows = extract_windows(&unit, mode, &bytes, 8);
        let first = windows
            .iter()
            .filter(|window| window.guest_rip == 0x1000)
            .map(|window| window.instruction_count)
            .collect::<Vec<_>>();

        assert_eq!(first, [1, 2, 3]);
    }

    #[test]
    fn rejects_conflicting_code_reads() {
        let mut unit = unit(&[0x90], &[0]);
        unit.events.push(FrontendEvent::CodeRead {
            guest_rip: 0x1000,
            result: Ok(vec![0xcc]),
        });

        assert!(unit_code(&unit).is_none());
    }

    #[test]
    fn unit_fingerprint_ignores_aslr_but_preserves_code_identity() {
        let code = [0x48, 0x31, 0xc0, 0x48, 0xff, 0xc0];
        let first = unit_at(0x1000, &code, &[0, 3]);
        let relocated = unit_at(0x7f00_0000, &code, &[0, 3]);
        let changed = unit_at(0x7f00_0000, &[0x48, 0x31, 0xc9, 0x48, 0xff, 0xc0], &[0, 3]);
        let fingerprint = |unit: &Unit| {
            let (mode, bytes) = unit_code(unit).expect("unit code");
            unit_fingerprint(unit, mode, &bytes).expect("unit fingerprint")
        };

        assert_eq!(fingerprint(&first), fingerprint(&relocated));
        assert_ne!(fingerprint(&first), fingerprint(&changed));
    }

    #[test]
    fn semantic_coverage_includes_ordinary_instructions_and_pairs() {
        let instructions = decode(&[
            0x31, 0xc0, // xor eax, eax
            0x01, 0xc8, // add eax, ecx
            0x66, 0x0f, 0xef, 0xc0, // pxor xmm0, xmm0
        ]);
        let features = semantic_features(GuestMode::X86_64, &instructions);

        assert_eq!(
            features
                .iter()
                .filter(|feature| matches!(feature, SemanticFeature::Instruction { .. }))
                .count(),
            3
        );
        assert_eq!(
            features
                .iter()
                .filter(|feature| matches!(feature, SemanticFeature::Pair { .. }))
                .count(),
            2
        );
        assert_eq!(
            features
                .iter()
                .filter(|feature| matches!(feature, SemanticFeature::Triple { .. }))
                .count(),
            1
        );
    }

    #[test]
    fn semantic_coverage_distinguishes_destructive_register_aliases() {
        let zeroing = semantic_features(GuestMode::X86_64, &decode(&[0x31, 0xc0]));
        let binary = semantic_features(GuestMode::X86_64, &decode(&[0x31, 0xc8]));

        assert_ne!(zeroing, binary);
    }

    #[test]
    fn semantic_coverage_tracks_immediates_and_memory_alignment() {
        let immediate_one =
            semantic_features(GuestMode::X86_64, &decode(&[0x05, 0x01, 0x00, 0x00, 0x00]));
        let immediate_two =
            semantic_features(GuestMode::X86_64, &decode(&[0x05, 0x02, 0x00, 0x00, 0x00]));
        let aligned = semantic_features(GuestMode::X86_64, &decode(&[0x8b, 0x41, 0x00]));
        let unaligned = semantic_features(GuestMode::X86_64, &decode(&[0x8b, 0x41, 0x01]));

        assert_ne!(immediate_one, immediate_two);
        assert_ne!(aligned, unaligned);
    }

    #[test]
    fn semantic_coverage_tracks_cross_instruction_register_flow() {
        let dependent = semantic_features(GuestMode::X86_64, &decode(&[0x89, 0xc8, 0x01, 0xc2]));
        let independent = semantic_features(GuestMode::X86_64, &decode(&[0x89, 0xc8, 0x01, 0xda]));

        assert_ne!(dependent, independent);
    }

    #[test]
    fn coverage_replacement_prefers_redundant_windows() {
        let first = feature(1);
        let shared = feature(2);
        let second = feature(3);
        let selected = vec![
            candidate(vec![first, shared]),
            candidate(vec![shared, second]),
        ];
        let counts = BTreeMap::from([(first, 1), (shared, 2), (second, 1)]);

        assert_eq!(replacement_candidate(&selected, &counts), Some((0, 1)));
    }
}
