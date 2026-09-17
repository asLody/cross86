#![no_std]
#![forbid(unsafe_op_in_unsafe_fn)]
#![allow(missing_docs)]

//! Stable binary records for deterministic translation replay.

extern crate alloc;

use alloc::boxed::Box;
use alloc::vec::Vec;
use core::fmt;

const MAGIC: [u8; 8] = *b"C86TRACE";
const VERSION: u16 = 5;
pub const FRAME_HEADER_BYTES: usize = 20;
const HEADER_FRAME: u16 = 1;
const UNIT_FRAME: u16 = 2;

#[derive(Copy, Clone)]
struct FrameHeader {
    kind: u16,
    payload_len: usize,
    checksum: u32,
}

#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct TraceHeader {
    pub process_id: u32,
    pub program: Vec<u8>,
}

#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
pub struct BackendConfig {
    pub host_features: u64,
    pub reserved_gprs: u32,
    pub reserved_vectors: u32,
    pub tso_mode: u8,
    pub vector_tso_mode: u8,
    pub x87_precision: u8,
    pub pause_mode: u8,
    /// Legacy deterministic-execution bit retained for trace format compatibility.
    pub fixed_tsc: bool,
    pub strict_simd_alignment: bool,
    pub precise_faults: bool,
    pub fuse_memory_across_instructions: bool,
    pub callret_guard_pages: bool,
    pub interrupt_polling: bool,
    pub software_interrupt_abi: u8,
    pub counter_hz: u32,
    pub guest_hz: u32,
    pub cpuid_denominator: u32,
    pub cpuid_numerator: u32,
    pub counter_to_guest_multiplier: u64,
    pub counter_to_guest_shift: u8,
    pub guest_to_counter_multiplier: u64,
    pub guest_to_counter_shift: u8,
    pub tsc_aux: u32,
}

#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
pub struct CompileRequest {
    pub guest_rip: u64,
    pub instruction_limit: u16,
    pub block_limit: u16,
    pub guest_mode: u8,
    pub single_instruction: bool,
    pub record_source_map: bool,
    pub code_validation: bool,
    pub context: u64,
}

#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
pub struct UnitMetrics {
    pub guest_instructions: u16,
    pub ir_instructions: u32,
    pub ir_blocks: u16,
    pub body_word_offset: u32,
    pub epilogue_byte_offset: u32,
    pub exit_count: u16,
}

#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct SourceLocation {
    pub image: Vec<u8>,
    pub file_offset: u64,
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct SourceLocationRef<'a> {
    pub image: &'a [u8],
    pub file_offset: u64,
}

#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
pub struct CodeMapping {
    pub guest_rip: u64,
    pub host_word: u32,
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct AddressRange {
    pub start: u64,
    pub end: u64,
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
#[repr(u8)]
pub enum MemoryError {
    Unmapped = 1,
    NotExecutable = 2,
    Fault = 3,
}

impl MemoryError {
    fn decode(value: u8) -> Result<Self, DecodeError> {
        match value {
            1 => Ok(Self::Unmapped),
            2 => Ok(Self::NotExecutable),
            3 => Ok(Self::Fault),
            _ => Err(DecodeError::InvalidMemoryError(value)),
        }
    }
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
#[repr(u8)]
pub enum MemoryOrderOverride {
    Inherit = 0,
    Relaxed = 1,
    Ordered = 2,
}

impl MemoryOrderOverride {
    fn decode(value: u8) -> Result<Self, DecodeError> {
        match value {
            0 => Ok(Self::Inherit),
            1 => Ok(Self::Relaxed),
            2 => Ok(Self::Ordered),
            _ => Err(DecodeError::InvalidMemoryOrder(value)),
        }
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum FrontendEvent {
    ReuseTranslation {
        guest_rip: u64,
        reusable: bool,
    },
    ExecutableRange {
        guest_rip: u64,
        result: Result<AddressRange, MemoryError>,
    },
    CodeRead {
        guest_rip: u64,
        result: Result<Vec<u8>, MemoryError>,
    },
    MemoryOrder {
        guest_rip: u64,
        order: MemoryOrderOverride,
    },
}

#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct Unit {
    pub sequence: u64,
    pub config: BackendConfig,
    pub request: CompileRequest,
    pub source: Option<SourceLocation>,
    pub metrics: UnitMetrics,
    pub code_map: Vec<CodeMapping>,
    pub events: Vec<FrontendEvent>,
    pub ir: Vec<u8>,
    pub code_words: Vec<u32>,
}

#[derive(Copy, Clone, Debug)]
pub struct UnitRef<'a> {
    pub sequence: u64,
    pub config: BackendConfig,
    pub request: CompileRequest,
    pub source: Option<SourceLocationRef<'a>>,
    pub metrics: UnitMetrics,
    pub code_map: &'a [CodeMapping],
    pub events: &'a [FrontendEvent],
    pub ir: &'a [u8],
    pub code_words: &'a [u32],
}

impl Unit {
    #[must_use]
    pub fn as_ref(&self) -> UnitRef<'_> {
        UnitRef {
            sequence: self.sequence,
            config: self.config,
            request: self.request,
            source: self.source.as_ref().map(|source| SourceLocationRef {
                image: &source.image,
                file_offset: source.file_offset,
            }),
            metrics: self.metrics,
            code_map: &self.code_map,
            events: &self.events,
            ir: &self.ir,
            code_words: &self.code_words,
        }
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum Record {
    Header(TraceHeader),
    Unit(Box<Unit>),
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum EncodeError {
    FrameTooLarge,
    TooManyEvents,
}

impl fmt::Display for EncodeError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::FrameTooLarge => formatter.write_str("translation trace frame is too large"),
            Self::TooManyEvents => formatter.write_str("translation trace has too many events"),
        }
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum DecodeError {
    Truncated,
    InvalidMagic,
    UnsupportedVersion(u16),
    UnknownFrame(u16),
    Checksum,
    Compression,
    TrailingPayload,
    InvalidBoolean(u8),
    InvalidMemoryError(u8),
    InvalidMemoryOrder(u8),
    UnknownEvent(u8),
    LengthOverflow,
}

impl fmt::Display for DecodeError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Truncated => formatter.write_str("truncated translation trace"),
            Self::InvalidMagic => formatter.write_str("invalid translation trace magic"),
            Self::UnsupportedVersion(version) => {
                write!(formatter, "unsupported translation trace version {version}")
            }
            Self::UnknownFrame(kind) => write!(formatter, "unknown translation trace frame {kind}"),
            Self::Checksum => formatter.write_str("translation trace checksum mismatch"),
            Self::Compression => formatter.write_str("invalid compressed translation trace frame"),
            Self::TrailingPayload => {
                formatter.write_str("translation trace frame has trailing data")
            }
            Self::InvalidBoolean(value) => {
                write!(formatter, "invalid translation trace boolean {value}")
            }
            Self::InvalidMemoryError(value) => {
                write!(formatter, "invalid translation trace memory error {value}")
            }
            Self::InvalidMemoryOrder(value) => {
                write!(formatter, "invalid translation trace memory order {value}")
            }
            Self::UnknownEvent(kind) => {
                write!(formatter, "unknown translation trace event {kind}")
            }
            Self::LengthOverflow => formatter.write_str("translation trace length overflow"),
        }
    }
}

#[derive(Debug, Default)]
pub struct FrameEncoder {
    payload: Vec<u8>,
    compressed: Vec<u8>,
    frame: Vec<u8>,
}

impl FrameEncoder {
    #[must_use]
    pub const fn new() -> Self {
        Self {
            payload: Vec::new(),
            compressed: Vec::new(),
            frame: Vec::new(),
        }
    }

    pub fn header(&mut self, header: &TraceHeader) -> Result<&[u8], EncodeError> {
        self.payload.clear();
        put_u32(&mut self.payload, header.process_id);
        put_bytes(&mut self.payload, &header.program)?;
        self.finish(HEADER_FRAME)
    }

    pub fn unit(&mut self, unit: &Unit) -> Result<&[u8], EncodeError> {
        self.unit_ref(unit.as_ref())
    }

    pub fn unit_ref(&mut self, unit: UnitRef<'_>) -> Result<&[u8], EncodeError> {
        self.payload.clear();
        put_u64(&mut self.payload, unit.sequence);
        encode_config(&mut self.payload, unit.config);
        encode_request(&mut self.payload, unit.request);
        encode_source(&mut self.payload, unit.source)?;
        encode_metrics(&mut self.payload, unit.metrics);
        let mapping_count =
            u32::try_from(unit.code_map.len()).map_err(|_| EncodeError::FrameTooLarge)?;
        put_u32(&mut self.payload, mapping_count);
        for mapping in unit.code_map {
            put_u64(&mut self.payload, mapping.guest_rip);
            put_u32(&mut self.payload, mapping.host_word);
        }
        let event_count =
            u32::try_from(unit.events.len()).map_err(|_| EncodeError::TooManyEvents)?;
        put_u32(&mut self.payload, event_count);
        for event in unit.events {
            encode_event(&mut self.payload, event)?;
        }
        put_bytes(&mut self.payload, unit.ir)?;
        let word_count =
            u32::try_from(unit.code_words.len()).map_err(|_| EncodeError::FrameTooLarge)?;
        put_u32(&mut self.payload, word_count);
        for &word in unit.code_words {
            put_u32(&mut self.payload, word);
        }
        self.compressed = lz4_flex::compress_prepend_size(&self.payload);
        encode_frame(&mut self.frame, UNIT_FRAME, &self.compressed)
    }

    fn finish(&mut self, kind: u16) -> Result<&[u8], EncodeError> {
        encode_frame(&mut self.frame, kind, &self.payload)
    }
}

fn encode_frame<'a>(
    frame: &'a mut Vec<u8>,
    kind: u16,
    payload: &[u8],
) -> Result<&'a [u8], EncodeError> {
    let payload_len = u32::try_from(payload.len()).map_err(|_| EncodeError::FrameTooLarge)?;
    let checksum = crc32c(payload);
    frame.clear();
    frame.reserve(FRAME_HEADER_BYTES.saturating_add(payload.len()));
    frame.extend_from_slice(&MAGIC);
    put_u16(frame, VERSION);
    put_u16(frame, kind);
    put_u32(frame, payload_len);
    put_u32(frame, checksum);
    frame.extend_from_slice(payload);
    Ok(frame)
}

pub struct FrameDecoder<'a> {
    bytes: &'a [u8],
    offset: usize,
}

impl<'a> FrameDecoder<'a> {
    #[must_use]
    pub const fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, offset: 0 }
    }

    pub fn next_record(&mut self) -> Result<Option<Record>, DecodeError> {
        if self.offset == self.bytes.len() {
            return Ok(None);
        }
        let header_end = self
            .offset
            .checked_add(FRAME_HEADER_BYTES)
            .ok_or(DecodeError::LengthOverflow)?;
        let header = self
            .bytes
            .get(self.offset..header_end)
            .ok_or(DecodeError::Truncated)?;
        let FrameHeader {
            kind,
            payload_len,
            checksum,
        } = decode_frame_header(header)?;
        let payload_end = header_end
            .checked_add(payload_len)
            .ok_or(DecodeError::LengthOverflow)?;
        let payload = self
            .bytes
            .get(header_end..payload_end)
            .ok_or(DecodeError::Truncated)?;
        if crc32c(payload) != checksum {
            return Err(DecodeError::Checksum);
        }
        self.offset = payload_end;

        match kind {
            HEADER_FRAME => decode_header(payload).map(|header| Some(Record::Header(header))),
            UNIT_FRAME => {
                let payload = lz4_flex::decompress_size_prepended(payload)
                    .map_err(|_| DecodeError::Compression)?;
                decode_unit_frame(&payload).map(|unit| Some(Record::Unit(Box::new(unit))))
            }
            _ => Err(DecodeError::UnknownFrame(kind)),
        }
    }
}

#[must_use = "the returned size is needed to read the complete frame"]
pub fn frame_size(header: &[u8]) -> Result<usize, DecodeError> {
    let header = decode_frame_header(header)?;
    FRAME_HEADER_BYTES
        .checked_add(header.payload_len)
        .ok_or(DecodeError::LengthOverflow)
}

fn decode_frame_header(header: &[u8]) -> Result<FrameHeader, DecodeError> {
    if header.len() != FRAME_HEADER_BYTES {
        return Err(DecodeError::Truncated);
    }
    if header.get(..MAGIC.len()) != Some(MAGIC.as_slice()) {
        return Err(DecodeError::InvalidMagic);
    }
    let mut header = Reader::new(&header[MAGIC.len()..]);
    let version = header.u16()?;
    if version != VERSION {
        return Err(DecodeError::UnsupportedVersion(version));
    }
    Ok(FrameHeader {
        kind: header.u16()?,
        payload_len: usize::try_from(header.u32()?).map_err(|_| DecodeError::LengthOverflow)?,
        checksum: header.u32()?,
    })
}

fn decode_header(payload: &[u8]) -> Result<TraceHeader, DecodeError> {
    let mut payload = Reader::new(payload);
    let header = TraceHeader {
        process_id: payload.u32()?,
        program: payload.bytes()?.to_vec(),
    };
    require_end(&payload)?;
    Ok(header)
}

fn decode_unit_frame(payload: &[u8]) -> Result<Unit, DecodeError> {
    let mut payload = Reader::new(payload);
    let unit = decode_unit(&mut payload)?;
    require_end(&payload)?;
    Ok(unit)
}

fn require_end(reader: &Reader<'_>) -> Result<(), DecodeError> {
    if reader.is_empty() {
        Ok(())
    } else {
        Err(DecodeError::TrailingPayload)
    }
}

fn encode_config(output: &mut Vec<u8>, config: BackendConfig) {
    put_u64(output, config.host_features);
    put_u32(output, config.reserved_gprs);
    put_u32(output, config.reserved_vectors);
    output.push(config.tso_mode);
    output.push(config.vector_tso_mode);
    output.push(config.pause_mode);
    output.push(config.fixed_tsc.into());
    output.push(config.strict_simd_alignment.into());
    output.push(config.callret_guard_pages.into());
    output.push(config.interrupt_polling.into());
    put_u32(output, config.counter_hz);
    put_u32(output, config.guest_hz);
    put_u32(output, config.cpuid_denominator);
    put_u32(output, config.cpuid_numerator);
    put_u64(output, config.counter_to_guest_multiplier);
    output.push(config.counter_to_guest_shift);
    output.push(config.software_interrupt_abi);
    output.push(config.x87_precision);
    output.push(config.precise_faults.into());
    output.push(config.fuse_memory_across_instructions.into());
    output.extend_from_slice(&[0; 3]);
    put_u64(output, config.guest_to_counter_multiplier);
    output.push(config.guest_to_counter_shift);
    output.extend_from_slice(&[0; 3]);
    put_u32(output, config.tsc_aux);
}

fn decode_config(input: &mut Reader<'_>) -> Result<BackendConfig, DecodeError> {
    let config = BackendConfig {
        host_features: input.u64()?,
        reserved_gprs: input.u32()?,
        reserved_vectors: input.u32()?,
        tso_mode: input.u8()?,
        vector_tso_mode: input.u8()?,
        pause_mode: input.u8()?,
        fixed_tsc: input.boolean()?,
        strict_simd_alignment: input.boolean()?,
        callret_guard_pages: input.boolean()?,
        interrupt_polling: input.boolean()?,
        counter_hz: input.u32()?,
        guest_hz: input.u32()?,
        cpuid_denominator: input.u32()?,
        cpuid_numerator: input.u32()?,
        counter_to_guest_multiplier: input.u64()?,
        counter_to_guest_shift: input.u8()?,
        software_interrupt_abi: input.u8()?,
        x87_precision: input.u8()?,
        precise_faults: input.boolean()?,
        fuse_memory_across_instructions: input.boolean()?,
        guest_to_counter_multiplier: {
            input.skip(3)?;
            input.u64()?
        },
        guest_to_counter_shift: input.u8()?,
        tsc_aux: {
            input.skip(3)?;
            input.u32()?
        },
    };
    Ok(config)
}

fn encode_request(output: &mut Vec<u8>, request: CompileRequest) {
    put_u64(output, request.guest_rip);
    put_u16(output, request.instruction_limit);
    put_u16(output, request.block_limit);
    output.push(request.guest_mode);
    let flags = u8::from(request.single_instruction)
        | u8::from(request.record_source_map) << 1
        | u8::from(request.code_validation) << 2;
    output.push(flags);
    put_u64(output, request.context);
}

fn decode_request(input: &mut Reader<'_>) -> Result<CompileRequest, DecodeError> {
    let guest_rip = input.u64()?;
    let instruction_limit = input.u16()?;
    let block_limit = input.u16()?;
    let guest_mode = input.u8()?;
    let flags = input.u8()?;
    Ok(CompileRequest {
        guest_rip,
        instruction_limit,
        block_limit,
        guest_mode,
        single_instruction: flags & 1 != 0,
        record_source_map: flags & 2 != 0,
        code_validation: flags & 4 != 0,
        context: input.u64()?,
    })
}

fn encode_source(
    output: &mut Vec<u8>,
    source: Option<SourceLocationRef<'_>>,
) -> Result<(), EncodeError> {
    output.push(source.is_some().into());
    if let Some(source) = source {
        put_u64(output, source.file_offset);
        put_bytes(output, source.image)?;
    }
    Ok(())
}

fn decode_source(input: &mut Reader<'_>) -> Result<Option<SourceLocation>, DecodeError> {
    if !input.boolean()? {
        return Ok(None);
    }
    Ok(Some(SourceLocation {
        file_offset: input.u64()?,
        image: input.bytes()?.to_vec(),
    }))
}

fn encode_metrics(output: &mut Vec<u8>, metrics: UnitMetrics) {
    put_u16(output, metrics.guest_instructions);
    put_u32(output, metrics.ir_instructions);
    put_u16(output, metrics.ir_blocks);
    put_u32(output, metrics.body_word_offset);
    put_u32(output, metrics.epilogue_byte_offset);
    put_u16(output, metrics.exit_count);
}

fn decode_metrics(input: &mut Reader<'_>) -> Result<UnitMetrics, DecodeError> {
    Ok(UnitMetrics {
        guest_instructions: input.u16()?,
        ir_instructions: input.u32()?,
        ir_blocks: input.u16()?,
        body_word_offset: input.u32()?,
        epilogue_byte_offset: input.u32()?,
        exit_count: input.u16()?,
    })
}

fn encode_event(output: &mut Vec<u8>, event: &FrontendEvent) -> Result<(), EncodeError> {
    match event {
        FrontendEvent::ExecutableRange { guest_rip, result } => {
            output.push(1);
            put_u64(output, *guest_rip);
            match result {
                Ok(range) => {
                    output.push(0);
                    put_u64(output, range.start);
                    put_u64(output, range.end);
                }
                Err(error) => output.push(*error as u8),
            }
        }
        FrontendEvent::CodeRead { guest_rip, result } => {
            output.push(2);
            put_u64(output, *guest_rip);
            match result {
                Ok(bytes) => {
                    output.push(0);
                    put_bytes(output, bytes)?;
                }
                Err(error) => output.push(*error as u8),
            }
        }
        FrontendEvent::MemoryOrder { guest_rip, order } => {
            output.push(3);
            put_u64(output, *guest_rip);
            output.push(*order as u8);
        }
        FrontendEvent::ReuseTranslation {
            guest_rip,
            reusable,
        } => {
            output.push(4);
            put_u64(output, *guest_rip);
            output.push(u8::from(*reusable));
        }
    }
    Ok(())
}

fn decode_event(input: &mut Reader<'_>) -> Result<FrontendEvent, DecodeError> {
    let kind = input.u8()?;
    let guest_rip = input.u64()?;
    let result = input.u8()?;
    match kind {
        1 => Ok(FrontendEvent::ExecutableRange {
            guest_rip,
            result: if result == 0 {
                Ok(AddressRange {
                    start: input.u64()?,
                    end: input.u64()?,
                })
            } else {
                Err(MemoryError::decode(result)?)
            },
        }),
        2 => Ok(FrontendEvent::CodeRead {
            guest_rip,
            result: if result == 0 {
                Ok(input.bytes()?.to_vec())
            } else {
                Err(MemoryError::decode(result)?)
            },
        }),
        3 => Ok(FrontendEvent::MemoryOrder {
            guest_rip,
            order: MemoryOrderOverride::decode(result)?,
        }),
        4 => Ok(FrontendEvent::ReuseTranslation {
            guest_rip,
            reusable: match result {
                0 => false,
                1 => true,
                value => return Err(DecodeError::InvalidBoolean(value)),
            },
        }),
        _ => Err(DecodeError::UnknownEvent(kind)),
    }
}

fn decode_unit(input: &mut Reader<'_>) -> Result<Unit, DecodeError> {
    let sequence = input.u64()?;
    let config = decode_config(input)?;
    let request = decode_request(input)?;
    let source = decode_source(input)?;
    let metrics = decode_metrics(input)?;
    let mapping_count = usize::try_from(input.u32()?).map_err(|_| DecodeError::LengthOverflow)?;
    let mut code_map = Vec::with_capacity(mapping_count);
    for _ in 0..mapping_count {
        code_map.push(CodeMapping {
            guest_rip: input.u64()?,
            host_word: input.u32()?,
        });
    }
    let event_count = usize::try_from(input.u32()?).map_err(|_| DecodeError::LengthOverflow)?;
    let mut events = Vec::with_capacity(event_count);
    for _ in 0..event_count {
        events.push(decode_event(input)?);
    }
    let ir = input.bytes()?.to_vec();
    let word_count = usize::try_from(input.u32()?).map_err(|_| DecodeError::LengthOverflow)?;
    let mut code_words = Vec::with_capacity(word_count);
    for _ in 0..word_count {
        code_words.push(input.u32()?);
    }
    Ok(Unit {
        sequence,
        config,
        request,
        source,
        metrics,
        code_map,
        events,
        ir,
        code_words,
    })
}

fn put_bytes(output: &mut Vec<u8>, bytes: &[u8]) -> Result<(), EncodeError> {
    let len = u32::try_from(bytes.len()).map_err(|_| EncodeError::FrameTooLarge)?;
    put_u32(output, len);
    output.extend_from_slice(bytes);
    Ok(())
}

fn put_u16(output: &mut Vec<u8>, value: u16) {
    output.extend_from_slice(&value.to_le_bytes());
}

fn put_u32(output: &mut Vec<u8>, value: u32) {
    output.extend_from_slice(&value.to_le_bytes());
}

fn put_u64(output: &mut Vec<u8>, value: u64) {
    output.extend_from_slice(&value.to_le_bytes());
}

struct Reader<'a> {
    bytes: &'a [u8],
    offset: usize,
}

impl<'a> Reader<'a> {
    const fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, offset: 0 }
    }

    fn is_empty(&self) -> bool {
        self.offset == self.bytes.len()
    }

    fn u8(&mut self) -> Result<u8, DecodeError> {
        let value = *self.bytes.get(self.offset).ok_or(DecodeError::Truncated)?;
        self.offset += 1;
        Ok(value)
    }

    fn boolean(&mut self) -> Result<bool, DecodeError> {
        match self.u8()? {
            0 => Ok(false),
            1 => Ok(true),
            value => Err(DecodeError::InvalidBoolean(value)),
        }
    }

    fn u16(&mut self) -> Result<u16, DecodeError> {
        let bytes = self.take(2)?;
        Ok(u16::from_le_bytes([bytes[0], bytes[1]]))
    }

    fn u32(&mut self) -> Result<u32, DecodeError> {
        let bytes = self.take(4)?;
        Ok(u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
    }

    fn u64(&mut self) -> Result<u64, DecodeError> {
        let bytes = self.take(8)?;
        Ok(u64::from_le_bytes([
            bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
        ]))
    }

    fn bytes(&mut self) -> Result<&'a [u8], DecodeError> {
        let len = usize::try_from(self.u32()?).map_err(|_| DecodeError::LengthOverflow)?;
        self.take(len)
    }

    fn skip(&mut self, len: usize) -> Result<(), DecodeError> {
        let _ = self.take(len)?;
        Ok(())
    }

    fn take(&mut self, len: usize) -> Result<&'a [u8], DecodeError> {
        let end = self
            .offset
            .checked_add(len)
            .ok_or(DecodeError::LengthOverflow)?;
        let bytes = self
            .bytes
            .get(self.offset..end)
            .ok_or(DecodeError::Truncated)?;
        self.offset = end;
        Ok(bytes)
    }
}

fn crc32c(bytes: &[u8]) -> u32 {
    let mut crc = !0_u32;
    for &byte in bytes {
        let index = usize::from((crc as u8) ^ byte);
        crc = CRC32C_TABLE[index] ^ (crc >> 8);
    }
    !crc
}

const CRC32C_TABLE: [u32; 256] = crc32c_table();

const fn crc32c_table() -> [u32; 256] {
    let mut table = [0_u32; 256];
    let mut index = 0;
    while index < table.len() {
        let mut value = index as u32;
        let mut bit = 0;
        while bit < 8 {
            value = if value & 1 == 0 {
                value >> 1
            } else {
                value >> 1 ^ 0x82f6_3b78
            };
            bit += 1;
        }
        table[index] = value;
        index += 1;
    }
    table
}

#[cfg(test)]
mod tests {
    use alloc::vec;

    use super::*;

    #[test]
    fn frames_round_trip_and_detect_corruption() {
        let unit = Unit {
            sequence: 7,
            config: BackendConfig {
                host_features: 0x1234,
                tso_mode: 2,
                x87_precision: 1,
                ..BackendConfig::default()
            },
            request: CompileRequest {
                guest_rip: 0x4000,
                instruction_limit: 64,
                guest_mode: 64,
                context: 9,
                ..CompileRequest::default()
            },
            source: Some(SourceLocation {
                image: b"/bin/test".to_vec(),
                file_offset: 0x1234,
            }),
            metrics: UnitMetrics {
                guest_instructions: 2,
                ir_instructions: 4,
                ir_blocks: 1,
                body_word_offset: 3,
                epilogue_byte_offset: 24,
                exit_count: 1,
            },
            code_map: vec![CodeMapping {
                guest_rip: 0x4000,
                host_word: 3,
            }],
            events: vec![
                FrontendEvent::ReuseTranslation {
                    guest_rip: 0x4000,
                    reusable: false,
                },
                FrontendEvent::ReuseTranslation {
                    guest_rip: 0x4001,
                    reusable: true,
                },
                FrontendEvent::ExecutableRange {
                    guest_rip: 0x4000,
                    result: Ok(AddressRange {
                        start: 0x4000,
                        end: 0x5000,
                    }),
                },
                FrontendEvent::CodeRead {
                    guest_rip: 0x4000,
                    result: Ok(vec![0x90, 0xc3]),
                },
                FrontendEvent::MemoryOrder {
                    guest_rip: 0x4000,
                    order: MemoryOrderOverride::Ordered,
                },
            ],
            ir: b"block b0\n".to_vec(),
            code_words: vec![0xd503_201f],
        };
        let mut encoder = FrameEncoder::new();
        let header = encoder
            .header(&TraceHeader {
                process_id: 42,
                program: b"/bin/test".to_vec(),
            })
            .unwrap_or_else(|error| panic!("header encode failed: {error}"))
            .to_vec();
        let encoded = encoder
            .unit(&unit)
            .unwrap_or_else(|error| panic!("unit encode failed: {error}"))
            .to_vec();
        assert_eq!(
            frame_size(&encoded[..FRAME_HEADER_BYTES]),
            Ok(encoded.len())
        );
        let mut bytes = header;
        bytes.extend_from_slice(&encoded);

        let mut decoder = FrameDecoder::new(&bytes);
        assert_eq!(
            decoder
                .next_record()
                .unwrap_or_else(|error| panic!("header decode failed: {error}")),
            Some(Record::Header(TraceHeader {
                process_id: 42,
                program: b"/bin/test".to_vec(),
            }))
        );
        assert_eq!(
            decoder
                .next_record()
                .unwrap_or_else(|error| panic!("unit decode failed: {error}")),
            Some(Record::Unit(Box::new(unit)))
        );
        assert_eq!(
            decoder
                .next_record()
                .unwrap_or_else(|error| panic!("end decode failed: {error}")),
            None
        );

        let last = bytes.len() - 1;
        bytes[last] ^= 1;
        let mut decoder = FrameDecoder::new(&bytes);
        let _ = decoder.next_record();
        assert_eq!(decoder.next_record(), Err(DecodeError::Checksum));
    }
}
