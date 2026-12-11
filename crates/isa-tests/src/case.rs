use core::fmt;
use std::collections::BTreeMap;

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum ProfilePredicate {
    Has(String),
    Eq { key: String, value: String },
    Ne { key: String, value: String },
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct MemoryMapSpec {
    pub base: u64,
    pub permissions: String,
    pub size: usize,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct FaultExpectation {
    pub signal: Option<u8>,
    pub trap: Option<u8>,
    pub si_code: Option<u8>,
    pub error_code: Option<u16>,
    pub address: Option<u64>,
    pub rip: Option<u64>,
}

#[derive(Copy, Clone, Debug, Eq, PartialEq, Ord, PartialOrd)]
pub enum SegmentBaseRegister {
    Fs,
    Gs,
}

#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct CaseConfig {
    pub guest_mode: GuestModeConfig,
    pub profile: Vec<ProfilePredicate>,
    pub init_reg: BTreeMap<String, u64>,
    pub init_segbase: BTreeMap<(SegmentBaseRegister, u16), u64>,
    pub init_map: Vec<MemoryMapSpec>,
    pub init_mem: BTreeMap<u64, Vec<u8>>,
    pub expect_reg: BTreeMap<String, u64>,
    pub expect_mem: BTreeMap<u64, Vec<u8>>,
    pub expect_fault: Option<FaultExpectation>,
    pub expect_exit: Option<String>,
    pub check_all: bool,
    pub block_budget: Option<(u16, u16)>,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct AsmCaseDocument {
    pub config: CaseConfig,
    pub asm_body: String,
}

#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
pub enum GuestModeConfig {
    X86,
    #[default]
    X86_64,
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
enum SectionKind {
    Profile,
    InitReg,
    InitSegbase,
    InitMap,
    InitMem,
    ExpectReg,
    ExpectMem,
    ExpectFault,
    ExpectExit,
}

#[derive(Clone, Debug, Eq, PartialEq)]
struct PendingMemAssignment {
    section: SectionKind,
    addr: u64,
    bytes: Vec<u8>,
    start_line: usize,
}

impl SectionKind {
    #[inline]
    fn parse(name: &str) -> Option<Self> {
        match name {
            "profile" => Some(Self::Profile),
            "init.reg" => Some(Self::InitReg),
            "init.segbase" => Some(Self::InitSegbase),
            "init.map" => Some(Self::InitMap),
            "init.mem" => Some(Self::InitMem),
            "expect.reg" => Some(Self::ExpectReg),
            "expect.mem" => Some(Self::ExpectMem),
            "expect.fault" => Some(Self::ExpectFault),
            "expect.exit" => Some(Self::ExpectExit),
            _ => None,
        }
    }
}

pub fn parse_case_document(text: &str) -> Result<AsmCaseDocument, String> {
    let mut config_lines = Vec::new();
    let mut asm_lines = Vec::new();
    let mut found_delimiter = false;

    for line in text.lines() {
        if !found_delimiter && line.trim() == "--------" {
            found_delimiter = true;
            continue;
        }
        if found_delimiter {
            asm_lines.push(line);
        } else {
            config_lines.push(line);
        }
    }

    if !found_delimiter {
        return Ok(AsmCaseDocument {
            config: CaseConfig::default(),
            asm_body: text.to_owned(),
        });
    }

    let asm_body = asm_lines.join("\n");
    if asm_body.trim().is_empty() {
        return Err("missing asm body after delimiter".to_owned());
    }

    let config = parse_config_lines(&config_lines)?;
    Ok(AsmCaseDocument { config, asm_body })
}

fn parse_config_lines(lines: &[&str]) -> Result<CaseConfig, String> {
    let mut config = CaseConfig::default();
    let mut current_section: Option<SectionKind> = None;
    let mut pending_stack_rsp = false;
    let mut pending_mem: Option<PendingMemAssignment> = None;

    fn flush_pending_mem(
        config: &mut CaseConfig,
        pending: &mut Option<PendingMemAssignment>,
    ) -> Result<(), String> {
        let Some(pending) = pending.take() else {
            return Ok(());
        };
        if pending.bytes.is_empty() {
            return Err(line_error(
                pending.start_line,
                "memory assignment must contain at least one byte",
            ));
        }
        match pending.section {
            SectionKind::InitMem => {
                config.init_mem.insert(pending.addr, pending.bytes);
            }
            SectionKind::ExpectMem => {
                config.expect_mem.insert(pending.addr, pending.bytes);
            }
            _ => unreachable!("pending memory assignment must belong to a memory section"),
        }
        Ok(())
    }

    for (idx, raw_line) in lines.iter().enumerate() {
        let line_no = idx + 1;
        let line = raw_line.trim();
        if line.is_empty() || line.starts_with('#') || line.starts_with(';') {
            continue;
        }

        let is_mem_continuation = matches!(
            pending_mem.as_ref(),
            Some(pending)
                if Some(pending.section) == current_section
                    && raw_line.starts_with(char::is_whitespace)
                    && !line.starts_with('[')
                    && !line.starts_with('@')
                    && !line.contains('=')
        );
        if is_mem_continuation {
            let bytes = parse_mem_bytes(line_no, line)?;
            let Some(pending) = pending_mem.as_mut() else {
                return Err(format!(
                    "line {line_no}: memory bytes without a pending assignment"
                ));
            };
            pending.bytes.extend(bytes);
            continue;
        }

        flush_pending_mem(&mut config, &mut pending_mem)?;

        // Handle @ directives
        if let Some(directive_raw) = line.strip_prefix('@') {
            let directive = directive_raw.trim().to_ascii_lowercase();

            if let Some(rest) = directive.strip_prefix("exit ") {
                let tag = rest.trim();
                if tag.is_empty() {
                    return Err(line_error(line_no, "@exit requires a tag"));
                }
                if config.expect_exit.is_some() {
                    return Err(line_error(
                        line_no,
                        "@exit conflicts with [expect.exit] section",
                    ));
                }
                config.expect_exit = Some(tag.to_owned());
                continue;
            }

            if let Some(rest) = directive.strip_prefix("fault ") {
                let signal_str = rest.trim();
                if signal_str.is_empty() {
                    return Err(line_error(line_no, "@fault requires a signal"));
                }
                if config.expect_fault.is_some() {
                    return Err(line_error(
                        line_no,
                        "@fault conflicts with [expect.fault] section",
                    ));
                }
                let signal = parse_signal_value(line_no, signal_str)?;
                config.expect_fault = Some(FaultExpectation {
                    signal: Some(signal),
                    trap: None,
                    si_code: None,
                    error_code: None,
                    address: None,
                    rip: None,
                });
                continue;
            }

            if directive == "stack" {
                config.init_map.push(MemoryMapSpec {
                    base: 0x10000000,
                    permissions: "rw".to_owned(),
                    size: 8192,
                });
                pending_stack_rsp = true;
                continue;
            }

            if directive == "check_all" {
                config.check_all = true;
                continue;
            }

            if let Some(rest) = directive.strip_prefix("block_budget ") {
                config.block_budget = Some(parse_block_budget(line_no, rest.trim())?);
                continue;
            }

            if let Some(rest) = directive.strip_prefix("guest_mode ") {
                config.guest_mode = parse_guest_mode(line_no, rest.trim())?;
                continue;
            }

            return Err(line_error(
                line_no,
                format!("unknown directive '@{directive}'").as_str(),
            ));
        }

        if line.starts_with('[') {
            if !line.ends_with(']') {
                return Err(line_error(line_no, "section header must end with ']'"));
            }
            let body = line[1..line.len() - 1].trim().to_ascii_lowercase();
            let Some(section) = SectionKind::parse(body.as_str()) else {
                return Err(line_error(line_no, "unknown section"));
            };
            current_section = Some(section);
            continue;
        }

        let Some(section) = current_section else {
            return Err(line_error(
                line_no,
                "entry appears before any [section] header",
            ));
        };

        match section {
            SectionKind::Profile => {
                let predicate = parse_profile_predicate(line_no, line)?;
                config.profile.push(predicate);
            }
            SectionKind::InitReg => {
                let (name, value) = parse_key_u64_assignment(line_no, line)?;
                config.init_reg.insert(name, value);
            }
            SectionKind::InitSegbase => {
                let ((segment, selector), base) = parse_segbase_assignment(line_no, line)?;
                config.init_segbase.insert((segment, selector), base);
            }
            SectionKind::ExpectReg => {
                let (name, value) = parse_key_u64_assignment(line_no, line)?;
                config.expect_reg.insert(name, value);
            }
            SectionKind::InitMap => {
                let map = parse_map_assignment(line_no, line)?;
                config.init_map.push(map);
            }
            SectionKind::InitMem => {
                let (addr, bytes) = parse_mem_assignment_start(line_no, line)?;
                if let Some(bytes) = bytes {
                    config.init_mem.insert(addr, bytes);
                } else {
                    pending_mem = Some(PendingMemAssignment {
                        section,
                        addr,
                        bytes: Vec::new(),
                        start_line: line_no,
                    });
                }
            }
            SectionKind::ExpectMem => {
                let (addr, bytes) = parse_mem_assignment_start(line_no, line)?;
                if let Some(bytes) = bytes {
                    config.expect_mem.insert(addr, bytes);
                } else {
                    pending_mem = Some(PendingMemAssignment {
                        section,
                        addr,
                        bytes: Vec::new(),
                        start_line: line_no,
                    });
                }
            }
            SectionKind::ExpectFault => {
                let (key, value_raw) = parse_fault_kv(line_no, line)?;
                let fault = config.expect_fault.get_or_insert(FaultExpectation {
                    signal: None,
                    trap: None,
                    si_code: None,
                    error_code: None,
                    address: None,
                    rip: None,
                });
                match key.as_str() {
                    "signal" => {
                        fault.signal = Some(parse_signal_value(line_no, &value_raw)?);
                    }
                    "trap" | "trap_number" => {
                        fault.trap = Some(parse_trap_value(line_no, &value_raw)?);
                    }
                    "si_code" => {
                        fault.si_code = Some(parse_si_code_value(line_no, &value_raw)?);
                    }
                    "error_code" => {
                        let value = parse_u64(value_raw.as_str())
                            .map_err(|err| line_error(line_no, err.as_str()))?;
                        fault.error_code = Some(u16::try_from(value).map_err(|_| {
                            line_error(line_no, "error_code number out of u16 range")
                        })?);
                    }
                    "address" => {
                        let addr = parse_u64(value_raw.as_str())
                            .map_err(|err| line_error(line_no, err.as_str()))?;
                        fault.address = Some(addr);
                    }
                    "rip" => {
                        let offset = parse_u64(value_raw.as_str())
                            .map_err(|err| line_error(line_no, err.as_str()))?;
                        fault.rip = Some(offset);
                    }
                    _ => {
                        return Err(line_error(
                            line_no,
                            format!("unknown expect.fault key '{key}'").as_str(),
                        ));
                    }
                }
            }
            SectionKind::ExpectExit => {
                let (key, value_raw) = parse_fault_kv(line_no, line)?;
                if key != "tag" {
                    return Err(line_error(
                        line_no,
                        format!("unknown expect.exit key '{key}'").as_str(),
                    ));
                }
                config.expect_exit = Some(value_raw.to_ascii_lowercase());
            }
        }
    }

    flush_pending_mem(&mut config, &mut pending_mem)?;

    // Post-processing: @stack rsp
    if pending_stack_rsp && !config.init_reg.contains_key("rsp") {
        config.init_reg.insert("rsp".to_owned(), 0x10001000);
    }

    Ok(config)
}

fn parse_guest_mode(line_no: usize, raw: &str) -> Result<GuestModeConfig, String> {
    match raw {
        "x86" | "32" | "x86_32" => Ok(GuestModeConfig::X86),
        "x86_64" | "64" | "amd64" => Ok(GuestModeConfig::X86_64),
        _ => Err(line_error(
            line_no,
            "guest mode must be one of: x86, x86_64",
        )),
    }
}

fn parse_block_budget(line_no: usize, raw: &str) -> Result<(u16, u16), String> {
    let (instructions, blocks) = raw
        .split_once(',')
        .ok_or_else(|| line_error(line_no, "block budget must be <instructions>,<blocks>"))?;
    let parse = |value: &str, what: &str| {
        let parsed = value.trim().parse::<u16>().map_err(|_| {
            line_error(
                line_no,
                format!("block budget {what} must be a u16").as_str(),
            )
        })?;
        if parsed == 0 {
            return Err(line_error(
                line_no,
                format!("block budget {what} must be non-zero").as_str(),
            ));
        }
        Ok(parsed)
    };
    Ok((
        parse(instructions, "instructions")?,
        parse(blocks, "blocks")?,
    ))
}

fn parse_profile_predicate(line_no: usize, line: &str) -> Result<ProfilePredicate, String> {
    let lower = line.trim().to_ascii_lowercase();
    if let Some(rest) = lower.strip_prefix("has ") {
        let feature = normalize_symbol(rest);
        if feature.is_empty() {
            return Err(line_error(line_no, "profile 'has' requires a feature name"));
        }
        return Ok(ProfilePredicate::Has(feature));
    }

    if let Some((lhs, rhs)) = split_operator(lower.as_str(), "!=") {
        let key = normalize_symbol(lhs);
        let value = normalize_symbol(rhs);
        if key.is_empty() || value.is_empty() {
            return Err(line_error(line_no, "profile '!=' requires key and value"));
        }
        return Ok(ProfilePredicate::Ne { key, value });
    }

    if let Some((lhs, rhs)) = split_operator(lower.as_str(), "=") {
        let key = normalize_symbol(lhs);
        let value = normalize_symbol(rhs);
        if key.is_empty() || value.is_empty() {
            return Err(line_error(line_no, "profile '=' requires key and value"));
        }
        return Ok(ProfilePredicate::Eq { key, value });
    }

    if lower.contains(" in ") {
        return Err(line_error(
            line_no,
            "profile 'in [...]' is not supported; use exact '='",
        ));
    }

    Err(line_error(line_no, "invalid profile predicate"))
}

fn parse_key_u64_assignment(line_no: usize, line: &str) -> Result<(String, u64), String> {
    let Some((key_raw, value_raw)) = line.split_once('=') else {
        return Err(line_error(line_no, "expected assignment: key = value"));
    };
    let key = normalize_symbol(key_raw);
    if key.is_empty() {
        return Err(line_error(line_no, "assignment key cannot be empty"));
    }
    let value = parse_u64(value_raw.trim()).map_err(|err| line_error(line_no, err.as_str()))?;
    Ok((key, value))
}

fn parse_segbase_assignment(
    line_no: usize,
    line: &str,
) -> Result<((SegmentBaseRegister, u16), u64), String> {
    let Some((lhs_raw, base_raw)) = line.split_once('=') else {
        return Err(line_error(
            line_no,
            "expected segment-base assignment: fs:selector = base",
        ));
    };
    let Some((segment_raw, selector_raw)) = lhs_raw.trim().split_once(':') else {
        return Err(line_error(
            line_no,
            "segment-base key must be '<fs|gs>:<selector>'",
        ));
    };

    let segment = match normalize_symbol(segment_raw).as_str() {
        "fs" => SegmentBaseRegister::Fs,
        "gs" => SegmentBaseRegister::Gs,
        _ => {
            return Err(line_error(
                line_no,
                "segment-base register must be either 'fs' or 'gs'",
            ));
        }
    };

    let selector =
        parse_u64(selector_raw.trim()).map_err(|err| line_error(line_no, err.as_str()))?;
    let selector = u16::try_from(selector)
        .map_err(|_| line_error(line_no, "segment selector number out of u16 range"))?;
    let base = parse_u64(base_raw.trim()).map_err(|err| line_error(line_no, err.as_str()))?;

    Ok(((segment, selector), base))
}

fn parse_map_assignment(line_no: usize, line: &str) -> Result<MemoryMapSpec, String> {
    let Some((addr_raw, rhs_raw)) = line.split_once('=') else {
        return Err(line_error(
            line_no,
            "expected map assignment: addr = perm, size",
        ));
    };
    let base = parse_u64(addr_raw.trim()).map_err(|err| line_error(line_no, err.as_str()))?;

    let mut parts = rhs_raw.split(',');
    let Some(perm_raw) = parts.next() else {
        return Err(line_error(line_no, "map assignment missing permissions"));
    };
    let Some(size_raw) = parts.next() else {
        return Err(line_error(line_no, "map assignment missing size"));
    };
    if parts.next().is_some() {
        return Err(line_error(
            line_no,
            "map assignment has too many comma fields",
        ));
    }

    let permissions = normalize_symbol(perm_raw);
    if permissions.is_empty() {
        return Err(line_error(line_no, "map permissions cannot be empty"));
    }

    let size_u64 = parse_u64(size_raw.trim()).map_err(|err| line_error(line_no, err.as_str()))?;
    let size = usize::try_from(size_u64)
        .map_err(|_| line_error(line_no, "map size does not fit usize on this host"))?;
    if size == 0 {
        return Err(line_error(line_no, "map size must be non-zero"));
    }

    Ok(MemoryMapSpec {
        base,
        permissions,
        size,
    })
}

fn parse_mem_assignment_start(
    line_no: usize,
    line: &str,
) -> Result<(u64, Option<Vec<u8>>), String> {
    let Some((addr_raw, bytes_raw)) = line.split_once('=') else {
        return Err(line_error(
            line_no,
            "expected memory assignment: addr = <byte...>",
        ));
    };
    let addr = parse_u64(addr_raw.trim()).map_err(|err| line_error(line_no, err.as_str()))?;
    let bytes_raw = bytes_raw.trim();

    if bytes_raw.is_empty() {
        return Ok((addr, None));
    }

    let bytes = parse_mem_bytes(line_no, bytes_raw)?;
    Ok((addr, Some(bytes)))
}

fn parse_mem_bytes(line_no: usize, bytes_raw: &str) -> Result<Vec<u8>, String> {
    let bytes_raw = bytes_raw.trim();

    // Check for u64: or u32: prefix
    if let Some(hex_str) = bytes_raw.strip_prefix("u64:") {
        let value = parse_u64(hex_str.trim()).map_err(|err| line_error(line_no, err.as_str()))?;
        let bytes = value.to_le_bytes().to_vec();
        return Ok(bytes);
    }

    if let Some(hex_str) = bytes_raw.strip_prefix("u32:") {
        let value = parse_u64(hex_str.trim()).map_err(|err| line_error(line_no, err.as_str()))?;
        if value > u32::MAX as u64 {
            return Err(line_error(line_no, "u32: value out of range"));
        }
        let bytes = (value as u32).to_le_bytes().to_vec();
        return Ok(bytes);
    }

    let mut bytes = Vec::new();
    for token in bytes_raw.split(|ch: char| ch.is_whitespace() || ch == ',') {
        if token.is_empty() {
            continue;
        }
        let byte = parse_u8(token).map_err(|err| line_error(line_no, err.as_str()))?;
        bytes.push(byte);
    }
    if bytes.is_empty() {
        return Err(line_error(
            line_no,
            "memory assignment must contain at least one byte",
        ));
    }

    Ok(bytes)
}

fn parse_fault_kv(line_no: usize, line: &str) -> Result<(String, String), String> {
    let Some((key_raw, value_raw)) = line.split_once('=') else {
        return Err(line_error(line_no, "expected assignment: key = value"));
    };
    let key = normalize_symbol(key_raw);
    if key.is_empty() {
        return Err(line_error(line_no, "fault key cannot be empty"));
    }
    let value = value_raw.trim().to_owned();
    if value.is_empty() {
        return Err(line_error(line_no, "fault value cannot be empty"));
    }
    Ok((key, value))
}

fn parse_signal_value(line_no: usize, raw: &str) -> Result<u8, String> {
    let token = raw.trim().to_ascii_lowercase();
    match token.as_str() {
        "sigsegv" => Ok(11),
        "sigfpe" => Ok(8),
        "sigbus" => Ok(7),
        "sigtrap" => Ok(5),
        "sigill" => Ok(4),
        _ => {
            let num = parse_u64(raw.trim())
                .map_err(|_| line_error(line_no, format!("unknown signal '{raw}'").as_str()))?;
            u8::try_from(num).map_err(|_| line_error(line_no, "signal number out of u8 range"))
        }
    }
}

fn parse_trap_value(line_no: usize, raw: &str) -> Result<u8, String> {
    let token = raw.trim().to_ascii_lowercase();
    match token.as_str() {
        "de" | "#de" => Ok(runtime::fault::TrapVector::De as u8),
        "db" | "#db" => Ok(runtime::fault::TrapVector::Db as u8),
        "bp" | "#bp" => Ok(runtime::fault::TrapVector::Bp as u8),
        "of" | "#of" => Ok(runtime::fault::TrapVector::Of as u8),
        "br" | "#br" => Ok(runtime::fault::TrapVector::Br as u8),
        "ud" | "#ud" => Ok(runtime::fault::TrapVector::Ud as u8),
        "ss" | "#ss" => Ok(runtime::fault::TrapVector::Ss as u8),
        "gp" | "#gp" => Ok(runtime::fault::TrapVector::Gp as u8),
        "pf" | "#pf" => Ok(runtime::fault::TrapVector::Pf as u8),
        "ac" | "#ac" => Ok(runtime::fault::TrapVector::Ac as u8),
        _ => {
            let num = parse_u64(raw.trim())
                .map_err(|_| line_error(line_no, format!("unknown trap '{raw}'").as_str()))?;
            u8::try_from(num).map_err(|_| line_error(line_no, "trap number out of u8 range"))
        }
    }
}

fn parse_si_code_value(line_no: usize, raw: &str) -> Result<u8, String> {
    let token = raw.trim().to_ascii_lowercase();
    match token.as_str() {
        "kernel" | "si_kernel" => Ok(crate::linux_exception::SI_KERNEL),
        _ => {
            let num = parse_u64(raw.trim())
                .map_err(|_| line_error(line_no, format!("unknown si_code '{raw}'").as_str()))?;
            u8::try_from(num).map_err(|_| line_error(line_no, "si_code number out of u8 range"))
        }
    }
}

fn split_operator<'a>(line: &'a str, needle: &str) -> Option<(&'a str, &'a str)> {
    let idx = line.find(needle)?;
    let lhs = line[..idx].trim();
    let rhs = line[idx + needle.len()..].trim();
    Some((lhs, rhs))
}

fn parse_u64(raw: &str) -> Result<u64, String> {
    let token = raw.trim().replace('_', "");
    if token.is_empty() {
        return Err("numeric literal is empty".to_owned());
    }
    if let Some(hex) = token.strip_prefix("0x") {
        return u64::from_str_radix(hex, 16).map_err(|_| format!("invalid hex literal '{raw}'"));
    }
    token
        .parse::<u64>()
        .map_err(|_| format!("invalid decimal literal '{raw}'"))
}

fn parse_u8(raw: &str) -> Result<u8, String> {
    let token = raw.trim();
    let value = if let Some(hex) = token.strip_prefix("0x") {
        u64::from_str_radix(hex, 16).map_err(|_| format!("invalid byte '{raw}'"))?
    } else {
        u64::from_str_radix(token, 16).map_err(|_| format!("invalid byte '{raw}'"))?
    };
    if value > u8::MAX as u64 {
        return Err(format!("byte '{raw}' out of range"));
    }
    Ok(value as u8)
}

fn normalize_symbol(raw: &str) -> String {
    raw.trim()
        .trim_matches('"')
        .trim_matches('\'')
        .to_ascii_lowercase()
}

fn line_error(line_no: usize, msg: &str) -> String {
    format!("config line {line_no}: {msg}")
}

impl fmt::Display for ProfilePredicate {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Has(flag) => write!(f, "has {flag}"),
            Self::Eq { key, value } => write!(f, "{key} = {value}"),
            Self::Ne { key, value } => write!(f, "{key} != {value}"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_sections_with_delimiter() {
        let src = r#"
[profile]
tso_mode = acqrel
has rcpc2

[init.reg]
rax = 0x11
rdi = 0x1000

[init.map]
0x1000 = rw, 4096

[init.mem]
0x1000 = aa bb cc dd

[expect.reg]
rax = 0x11

[expect.mem]
0x1000 = aa bb cc dd
--------
mov [rdi], rax
"#;
        let parsed = match parse_case_document(src) {
            Ok(value) => value,
            Err(err) => panic!("parse failed: {err}"),
        };
        assert_eq!(parsed.config.profile.len(), 2);
        assert_eq!(parsed.config.init_reg.get("rax"), Some(&0x11));
        assert_eq!(parsed.config.init_map.len(), 1);
        assert_eq!(
            parsed.config.init_mem.get(&0x1000).map(|v| v.len()),
            Some(4)
        );
        assert!(parsed.asm_body.contains("mov [rdi], rax"));
    }

    #[test]
    fn parse_without_delimiter_treats_all_as_asm() {
        let src = "mov rax, rbx";
        let parsed = match parse_case_document(src) {
            Ok(value) => value,
            Err(err) => panic!("parse failed: {err}"),
        };
        assert!(parsed.config.init_reg.is_empty());
        assert_eq!(parsed.asm_body, src);
    }

    #[test]
    fn parse_guest_mode_directive() {
        let src = r#"
@guest_mode x86
--------
hlt
"#;
        let parsed = match parse_case_document(src) {
            Ok(value) => value,
            Err(err) => panic!("parse failed: {err}"),
        };
        assert_eq!(parsed.config.guest_mode, GuestModeConfig::X86);
    }

    #[test]
    fn parse_multiline_memory_assignment() {
        let src = r#"
[expect.mem]
0x1000 =
  aa bb
  cc dd
--------
hlt
"#;
        let parsed = match parse_case_document(src) {
            Ok(value) => value,
            Err(err) => panic!("parse failed: {err}"),
        };
        assert_eq!(
            parsed.config.expect_mem.get(&0x1000),
            Some(&vec![0xaa, 0xbb, 0xcc, 0xdd])
        );
    }

    #[test]
    fn parse_init_segbase_section() {
        let src = r#"
[init.segbase]
fs:0x1357 = 0x20
gs:0x2468 = 0x40
--------
hlt
"#;
        let parsed = match parse_case_document(src) {
            Ok(value) => value,
            Err(err) => panic!("parse failed: {err}"),
        };
        assert_eq!(
            parsed
                .config
                .init_segbase
                .get(&(SegmentBaseRegister::Fs, 0x1357)),
            Some(&0x20)
        );
        assert_eq!(
            parsed
                .config
                .init_segbase
                .get(&(SegmentBaseRegister::Gs, 0x2468)),
            Some(&0x40)
        );
    }

    #[test]
    fn parse_expect_fault_extended_fields() {
        let src = r#"
[expect.fault]
signal = sigtrap
trap = db
si_code = 1
error_code = 0
rip = 0x10
--------
int1
"#;
        let parsed = match parse_case_document(src) {
            Ok(value) => value,
            Err(err) => panic!("parse failed: {err}"),
        };
        assert_eq!(
            parsed.config.expect_fault,
            Some(FaultExpectation {
                signal: Some(crate::linux_exception::SIGTRAP),
                trap: Some(runtime::fault::TrapVector::Db as u8),
                si_code: Some(1),
                error_code: Some(0),
                address: None,
                rip: Some(0x10),
            })
        );
    }
}
