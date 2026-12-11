//! Coverage audit for crosscheck generators versus implemented backend opcodes.

use iced_x86::{Code, FlowControl};
use runtime::frontend::GuestMode;
use std::collections::{BTreeMap, BTreeSet};

use crate::features::X86Features;
use crate::{filter, generate};

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub enum GapReason {
    ControlFlow,
    FeatureState,
    GeneratorGap,
    IoPort,
    NonDeterministic,
    OsMediated,
    Privileged,
    Pseudo,
    SegmentState,
    StringOp,
}

impl GapReason {
    pub fn label(self) -> &'static str {
        match self {
            GapReason::ControlFlow => "control-flow",
            GapReason::FeatureState => "feature-state",
            GapReason::GeneratorGap => "generator-gap",
            GapReason::IoPort => "io-port",
            GapReason::NonDeterministic => "non-deterministic",
            GapReason::OsMediated => "os-mediated",
            GapReason::Privileged => "privileged",
            GapReason::Pseudo => "pseudo",
            GapReason::SegmentState => "segment-state",
            GapReason::StringOp => "string-op",
        }
    }
}

#[derive(Clone, Debug)]
pub struct CoverageAudit {
    pub implemented_mode64: usize,
    pub covered: BTreeSet<Code>,
    pub missing: BTreeMap<GapReason, Vec<Code>>,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct TemplateShapeGap {
    pub code: Code,
    pub shape: generate::TemplateShape,
}

#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct TemplateShapeAudit {
    pub gaps: Vec<TemplateShapeGap>,
}

impl TemplateShapeAudit {
    pub fn gap_count(&self) -> usize {
        self.gaps.len()
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct TemplateImmediateGap {
    pub code: Code,
    pub immediate: generate::TemplateImmediateSpec,
}

#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct TemplateImmediateAudit {
    pub gaps: Vec<TemplateImmediateGap>,
}

impl TemplateImmediateAudit {
    pub fn gap_count(&self) -> usize {
        self.gaps.len()
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct TemplateRegisterGap {
    pub code: Code,
    pub register: generate::TemplateRegisterSpec,
}

#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct TemplateRegisterAudit {
    pub gaps: Vec<TemplateRegisterGap>,
}

impl TemplateRegisterAudit {
    pub fn gap_count(&self) -> usize {
        self.gaps.len()
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct TemplateFlagGap {
    pub code: Code,
    pub bucket: generate::TemplateFlagBucket,
}

#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct TemplateFlagAudit {
    pub gaps: Vec<TemplateFlagGap>,
}

impl TemplateFlagAudit {
    pub fn gap_count(&self) -> usize {
        self.gaps.len()
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct TemplatePrefixGap {
    pub code: Code,
    pub prefix: generate::TemplatePrefixForm,
}

#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct TemplatePrefixAudit {
    pub gaps: Vec<TemplatePrefixGap>,
}

impl TemplatePrefixAudit {
    pub fn gap_count(&self) -> usize {
        self.gaps.len()
    }
}

impl CoverageAudit {
    pub fn total_missing(&self) -> usize {
        self.missing.values().map(Vec::len).sum()
    }

    pub fn generator_gap_count(&self) -> usize {
        self.missing
            .get(&GapReason::GeneratorGap)
            .map_or(0, Vec::len)
    }
}

const AUDIT_WORKER_STACK_BYTES: usize = 64 * 1024 * 1024;

/// Audits recurse deeply through the template space, so they run on a
/// worker thread with a large stack.
fn on_audit_worker<T: Send + 'static>(work: impl FnOnce() -> T + Send + 'static) -> T {
    let worker = std::thread::Builder::new()
        .stack_size(AUDIT_WORKER_STACK_BYTES)
        .spawn(work);
    let Ok(worker) = worker else {
        panic!("failed to spawn coverage-audit worker");
    };
    let Ok(result) = worker.join() else {
        panic!("coverage-audit worker panicked");
    };
    result
}

pub fn audit(available_features: X86Features) -> CoverageAudit {
    on_audit_worker(move || audit_inner(available_features))
}

fn audit_inner(available_features: X86Features) -> CoverageAudit {
    let implemented_codes = Code::values()
        .filter(|&code| backend_aarch64::introspection::is_supported_code(code))
        .filter(|code| code.op_code().mode64())
        .filter(|&code| !filter::is_architecturally_invalid_encoding(code))
        .filter(|&code| !filter::is_architecturally_invalid_in_long_mode(code))
        .filter(|&code| !is_not_decoded_default_alias(code))
        .filter(|&code| !is_pseudo(code))
        .collect::<BTreeSet<_>>();
    let covered = implemented_codes
        .iter()
        .copied()
        .filter(|&code| {
            generate::can_generate_deterministic_case(
                GuestMode::X86_64,
                true,
                available_features,
                code,
            )
        })
        .collect::<BTreeSet<_>>();
    let mut missing: BTreeMap<GapReason, Vec<Code>> = BTreeMap::new();

    for code in &implemented_codes {
        if covered.contains(code) {
            continue;
        }

        missing.entry(classify_gap(*code)).or_default().push(*code);
    }

    CoverageAudit {
        implemented_mode64: implemented_codes.len(),
        covered,
        missing,
    }
}

pub fn format_audit(audit: &CoverageAudit) -> String {
    format_audit_with_limit(audit, Some(24))
}

pub fn audit_template_shapes(available_features: X86Features) -> TemplateShapeAudit {
    on_audit_worker(move || audit_template_shapes_inner(GuestMode::X86_64, available_features))
}

pub fn audit_template_shapes_for_mode(
    guest_mode: GuestMode,
    available_features: X86Features,
) -> TemplateShapeAudit {
    on_audit_worker(move || audit_template_shapes_inner(guest_mode, available_features))
}

fn audit_template_shapes_inner(
    guest_mode: GuestMode,
    available_features: X86Features,
) -> TemplateShapeAudit {
    let codes = generate::template_codes(available_features);
    let mut gaps = Vec::new();

    for code in codes {
        if !code.op_code().is_available_in_mode(match guest_mode {
            GuestMode::X86_64 => 64,
            GuestMode::X86 => 32,
        }) {
            continue;
        }
        for &shape in generate::required_template_shapes_for_mode(guest_mode, code) {
            if !generate::can_generate_template_shape(
                guest_mode,
                true,
                available_features,
                code,
                shape,
            ) {
                gaps.push(TemplateShapeGap { code, shape });
            }
        }
    }

    TemplateShapeAudit { gaps }
}

pub fn audit_template_immediates(available_features: X86Features) -> TemplateImmediateAudit {
    on_audit_worker(move || audit_template_immediates_inner(GuestMode::X86_64, available_features))
}

pub fn audit_template_immediates_for_mode(
    guest_mode: GuestMode,
    available_features: X86Features,
) -> TemplateImmediateAudit {
    on_audit_worker(move || audit_template_immediates_inner(guest_mode, available_features))
}

fn audit_template_immediates_inner(
    guest_mode: GuestMode,
    available_features: X86Features,
) -> TemplateImmediateAudit {
    let codes = generate::template_codes(available_features);
    let mut gaps = Vec::new();

    for code in codes {
        if !code.op_code().is_available_in_mode(match guest_mode {
            GuestMode::X86_64 => 64,
            GuestMode::X86 => 32,
        }) {
            continue;
        }
        for immediate in generate::required_template_immediates(code) {
            if !generate::can_generate_template_immediate(
                guest_mode,
                true,
                available_features,
                code,
                immediate,
            ) {
                gaps.push(TemplateImmediateGap { code, immediate });
            }
        }
    }

    TemplateImmediateAudit { gaps }
}

pub fn audit_template_registers(available_features: X86Features) -> TemplateRegisterAudit {
    on_audit_worker(move || audit_template_registers_inner(GuestMode::X86_64, available_features))
}

pub fn audit_template_registers_for_mode(
    guest_mode: GuestMode,
    available_features: X86Features,
) -> TemplateRegisterAudit {
    on_audit_worker(move || audit_template_registers_inner(guest_mode, available_features))
}

fn audit_template_registers_inner(
    guest_mode: GuestMode,
    available_features: X86Features,
) -> TemplateRegisterAudit {
    let codes = generate::template_codes(available_features);
    let mut gaps = Vec::new();

    for code in codes {
        if !code.op_code().is_available_in_mode(match guest_mode {
            GuestMode::X86_64 => 64,
            GuestMode::X86 => 32,
        }) {
            continue;
        }
        for register in generate::required_template_registers_for_mode(guest_mode, code) {
            if !generate::can_generate_template_register(
                guest_mode,
                true,
                available_features,
                code,
                register,
            ) {
                gaps.push(TemplateRegisterGap { code, register });
            }
        }
    }

    TemplateRegisterAudit { gaps }
}

pub fn audit_template_flags(available_features: X86Features) -> TemplateFlagAudit {
    on_audit_worker(move || audit_template_flags_inner(GuestMode::X86_64, available_features))
}

pub fn audit_template_flags_for_mode(
    guest_mode: GuestMode,
    available_features: X86Features,
) -> TemplateFlagAudit {
    on_audit_worker(move || audit_template_flags_inner(guest_mode, available_features))
}

fn audit_template_flags_inner(
    guest_mode: GuestMode,
    available_features: X86Features,
) -> TemplateFlagAudit {
    let codes = generate::template_codes(available_features);
    let mut gaps = Vec::new();

    for code in codes {
        if !code.op_code().is_available_in_mode(match guest_mode {
            GuestMode::X86_64 => 64,
            GuestMode::X86 => 32,
        }) {
            continue;
        }
        for &bucket in generate::required_template_flag_buckets_for_mode(guest_mode, code) {
            if !generate::can_generate_template_flag_bucket(
                guest_mode,
                true,
                available_features,
                code,
                bucket,
            ) {
                gaps.push(TemplateFlagGap { code, bucket });
            }
        }
    }

    TemplateFlagAudit { gaps }
}

pub fn audit_template_prefixes(available_features: X86Features) -> TemplatePrefixAudit {
    on_audit_worker(move || audit_template_prefixes_inner(GuestMode::X86_64, available_features))
}

pub fn audit_template_prefixes_for_mode(
    guest_mode: GuestMode,
    available_features: X86Features,
) -> TemplatePrefixAudit {
    on_audit_worker(move || audit_template_prefixes_inner(guest_mode, available_features))
}

fn audit_template_prefixes_inner(
    guest_mode: GuestMode,
    available_features: X86Features,
) -> TemplatePrefixAudit {
    let codes = generate::template_codes(available_features);
    let mut gaps = Vec::new();

    for code in codes {
        if !code.op_code().is_available_in_mode(match guest_mode {
            GuestMode::X86_64 => 64,
            GuestMode::X86 => 32,
        }) {
            continue;
        }
        for &prefix in generate::required_template_prefix_forms(code) {
            if !generate::can_generate_template_prefix_form(
                guest_mode,
                true,
                available_features,
                code,
                prefix,
            ) {
                gaps.push(TemplatePrefixGap { code, prefix });
            }
        }
    }

    TemplatePrefixAudit { gaps }
}

pub fn format_audit_with_limit(audit: &CoverageAudit, preview_limit: Option<usize>) -> String {
    let mut out = String::new();
    out.push_str("crosscheck coverage audit\n");
    out.push_str(&format!(
        "implemented(mode64)={} covered={} missing={} generator_gaps={}\n",
        audit.implemented_mode64,
        audit.covered.len(),
        audit.total_missing(),
        audit.generator_gap_count()
    ));

    for (reason, codes) in &audit.missing {
        out.push_str(&format!("  {}: {}\n", reason.label(), codes.len()));
        match preview_limit {
            Some(limit) => {
                let preview = codes
                    .iter()
                    .take(limit)
                    .map(|code| format!("{code:?}"))
                    .collect::<Vec<_>>()
                    .join(", ");
                if !preview.is_empty() {
                    out.push_str("    ");
                    out.push_str(&preview);
                    if codes.len() > limit {
                        out.push_str(", ...");
                    }
                    out.push('\n');
                }
            }
            None => {
                for code in codes {
                    out.push_str("    ");
                    out.push_str(&format!("{code:?}"));
                    out.push('\n');
                }
            }
        }
    }

    out
}

pub fn format_template_prefix_audit(audit: &TemplatePrefixAudit) -> String {
    format_template_prefix_audit_with_limit(audit, Some(24))
}

pub fn format_template_prefix_audit_with_limit(
    audit: &TemplatePrefixAudit,
    preview_limit: Option<usize>,
) -> String {
    let mut out = String::new();
    out.push_str("crosscheck template prefix audit\n");
    out.push_str(&format!("gaps={}\n", audit.gap_count()));

    match preview_limit {
        Some(limit) => {
            for gap in audit.gaps.iter().take(limit) {
                out.push_str("  ");
                out.push_str(&format!("{:?} {}\n", gap.code, gap.prefix.label()));
            }
            if audit.gaps.len() > limit {
                out.push_str("  ...\n");
            }
        }
        None => {
            for gap in &audit.gaps {
                out.push_str("  ");
                out.push_str(&format!("{:?} {}\n", gap.code, gap.prefix.label()));
            }
        }
    }

    out
}

fn classify_gap(code: Code) -> GapReason {
    if is_non_deterministic(code) {
        return GapReason::NonDeterministic;
    }
    if is_os_mediated(code) {
        return GapReason::OsMediated;
    }
    if is_io(code) {
        return GapReason::IoPort;
    }
    if is_segment_state(code) {
        return GapReason::SegmentState;
    }
    if is_feature_state(code) {
        return GapReason::FeatureState;
    }
    if code.is_privileged() {
        return GapReason::Privileged;
    }
    if code.is_string_instruction() {
        return GapReason::StringOp;
    }
    if code.flow_control() != FlowControl::Next {
        return GapReason::ControlFlow;
    }
    if is_pseudo(code) {
        return GapReason::Pseudo;
    }
    GapReason::GeneratorGap
}

fn is_not_decoded_default_alias(code: Code) -> bool {
    matches!(
        code,
        Code::Fstenv_m14byte
            | Code::Fstenv_m28byte
            | Code::Feni
            | Code::Fdisi
            | Code::Fsetpm
            | Code::Fsave_m94byte
            | Code::Fsave_m108byte
    )
}

fn is_feature_state(code: Code) -> bool {
    matches!(
        code,
        Code::Xgetbv
            | Code::Xabort_imm8
            | Code::Xbegin_rel16
            | Code::Xbegin_rel32
            | Code::Xend
            | Code::Xtest
            | Code::Rdpkru
            | Code::Wrpkru
            | Code::Rdpid_r32
            | Code::Rdpid_r64
            | Code::Rdpmc
            | Code::Tpause_r32
            | Code::Tpause_r64
            | Code::Umonitor_r32
            | Code::Umonitor_r64
            | Code::Umwait_r32
            | Code::Umwait_r64
    )
}

fn is_segment_state(code: Code) -> bool {
    matches!(
        code,
        Code::Pushw_ES
            | Code::Pushd_ES
            | Code::Popw_ES
            | Code::Popd_ES
            | Code::Pushw_CS
            | Code::Pushd_CS
            | Code::Pushw_SS
            | Code::Pushd_SS
            | Code::Popw_SS
            | Code::Popd_SS
            | Code::Pushw_DS
            | Code::Pushd_DS
            | Code::Popw_DS
            | Code::Popd_DS
            | Code::Pushw_FS
            | Code::Pushd_FS
            | Code::Pushq_FS
            | Code::Popw_FS
            | Code::Popd_FS
            | Code::Popq_FS
            | Code::Pushw_GS
            | Code::Pushd_GS
            | Code::Pushq_GS
            | Code::Popw_GS
            | Code::Popd_GS
            | Code::Popq_GS
            | Code::Mov_rm16_Sreg
            | Code::Mov_r32m16_Sreg
            | Code::Mov_r64m16_Sreg
            | Code::Mov_Sreg_rm16
            | Code::Mov_Sreg_r32m16
            | Code::Mov_Sreg_r64m16
            | Code::Sgdt_m1632_16
            | Code::Sgdt_m1632
            | Code::Sgdt_m1664
            | Code::Sidt_m1632_16
            | Code::Sidt_m1632
            | Code::Sidt_m1664
            | Code::Sldt_rm16
            | Code::Sldt_r32m16
            | Code::Sldt_r64m16
            | Code::Str_rm16
            | Code::Str_r32m16
            | Code::Str_r64m16
            | Code::Lss_r16_m1616
            | Code::Lss_r32_m1632
            | Code::Lss_r64_m1664
            | Code::Lfs_r16_m1616
            | Code::Lfs_r32_m1632
            | Code::Lfs_r64_m1664
            | Code::Lgs_r16_m1616
            | Code::Lgs_r32_m1632
            | Code::Lgs_r64_m1664
            | Code::Rdfsbase_r32
            | Code::Rdfsbase_r64
            | Code::Rdgsbase_r32
            | Code::Rdgsbase_r64
            | Code::Wrfsbase_r32
            | Code::Wrfsbase_r64
            | Code::Wrgsbase_r32
            | Code::Wrgsbase_r64
    )
}

fn is_non_deterministic(code: Code) -> bool {
    matches!(
        code,
        Code::Rdtsc
            | Code::Rdtscp
            | Code::Rdrand_r16
            | Code::Rdrand_r32
            | Code::Rdrand_r64
            | Code::Rdseed_r16
            | Code::Rdseed_r32
            | Code::Rdseed_r64
            | Code::Cpuid
    )
}

fn is_os_mediated(code: Code) -> bool {
    crate::filter::is_os_mediated_code(code)
}

fn is_io(code: Code) -> bool {
    matches!(
        code,
        Code::In_AL_DX
            | Code::In_AX_DX
            | Code::In_EAX_DX
            | Code::In_AL_imm8
            | Code::In_AX_imm8
            | Code::In_EAX_imm8
            | Code::Out_DX_AL
            | Code::Out_DX_AX
            | Code::Out_DX_EAX
            | Code::Out_imm8_AL
            | Code::Out_imm8_AX
            | Code::Out_imm8_EAX
    )
}

fn is_pseudo(code: Code) -> bool {
    matches!(
        code,
        Code::DeclareByte
            | Code::DeclareWord
            | Code::DeclareDword
            | Code::DeclareQword
            | Code::INVALID
            // Under the default decoder options used by cross86, 0F 1F /r
            // register forms canonicalize to NOP_rm* instead of surfacing the
            // Reservednop_*_0F1F aliases. These aliases require
            // FORCE_RESERVED_NOP and are not part of the normal guest decode
            // domain that crosscheck audits.
            | Code::Reservednop_rm16_r16_0F1F
            | Code::Reservednop_rm32_r32_0F1F
            | Code::Reservednop_rm64_r64_0F1F
            // With the AMD decoder mode used by cross86 in 64-bit guests,
            // operand-bearing UD0 encodings canonicalize to the no-operand
            // Ud0 code. The rm variants are therefore not part of the default
            // runtime decode domain that crosscheck measures.
            | Code::Ud0_r16_rm16
            | Code::Ud0_r32_rm32
            | Code::Ud0_r64_rm64
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn coverage_audit_runs() {
        let audit = audit(X86Features::all_known());
        assert!(audit.implemented_mode64 > 0);
        assert!(audit.covered.len() > 0);
    }

    #[test]
    fn coverage_audit_has_no_generator_gaps() {
        let audit = audit(X86Features::all_known());
        assert_eq!(audit.generator_gap_count(), 0, "{}", format_audit(&audit));
    }

    #[test]
    fn coverage_audit_has_no_template_shape_gaps() {
        let audit = audit_template_shapes(X86Features::all_known());
        assert_eq!(
            audit.gap_count(),
            0,
            "template shape gaps: {:?}",
            audit.gaps
        );
    }

    #[test]
    fn coverage_audit_has_no_template_shape_gaps_x86() {
        let audit = audit_template_shapes_for_mode(GuestMode::X86, X86Features::all_known());
        assert_eq!(
            audit.gap_count(),
            0,
            "x86 template shape gaps: {:?}",
            audit.gaps
        );
    }

    #[test]
    fn coverage_audit_has_no_template_immediate_gaps() {
        let audit = audit_template_immediates(X86Features::all_known());
        assert_eq!(
            audit.gap_count(),
            0,
            "template immediate gaps: {:?}",
            audit.gaps
        );
    }

    #[test]
    fn coverage_audit_has_no_template_immediate_gaps_x86() {
        let audit = audit_template_immediates_for_mode(GuestMode::X86, X86Features::all_known());
        assert_eq!(
            audit.gap_count(),
            0,
            "x86 template immediate gaps: {:?}",
            audit.gaps
        );
    }

    #[test]
    fn coverage_audit_has_no_template_register_gaps() {
        let audit = audit_template_registers(X86Features::all_known());
        assert_eq!(
            audit.gap_count(),
            0,
            "template register gaps: {:?}",
            audit.gaps
        );
    }

    #[test]
    fn coverage_audit_has_no_template_register_gaps_x86() {
        let audit = audit_template_registers_for_mode(GuestMode::X86, X86Features::all_known());
        assert_eq!(
            audit.gap_count(),
            0,
            "x86 template register gaps: {:?}",
            audit.gaps
        );
    }

    #[test]
    fn coverage_audit_has_no_template_flag_gaps() {
        let audit = audit_template_flags(X86Features::all_known());
        assert_eq!(audit.gap_count(), 0, "template flag gaps: {:?}", audit.gaps);
    }

    #[test]
    fn coverage_audit_has_no_template_flag_gaps_x86() {
        let audit = audit_template_flags_for_mode(GuestMode::X86, X86Features::all_known());
        assert_eq!(
            audit.gap_count(),
            0,
            "x86 template flag gaps: {:?}",
            audit.gaps
        );
    }
}
