use alloc::vec::Vec;

use aarch64_codegen::{
    CodeBufferState, CompiledFault, CompiledFlags, CompiledRecoveryValue, CompiledSourceMap,
    CompiledStatepoint, RecoveryImmediate,
};
use code_cache::{Aarch64Artifact, ArtifactError, Relocation, RelocationBases, RelocationTarget};

use runtime::code::{CodeVersion, EntrypointTemplate, MappedCode};
use runtime::compile::{CodeImage, CompileOutput};
use runtime::memory::GuestRange;
use serde::{Deserialize, Serialize};

use crate::exception::ExceptionMetadata;
use crate::link::PendingLink;
use crate::recovery::CallReturnSite;

use super::atomic::AtomicSlowPath;
use super::split::SplitPlan;
use super::tso::TsoPatch;

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Aarch64CompileOutput {
    pub(crate) code_words: Vec<u32>,
    pub(crate) mapped_code: Option<MappedCode>,
    pub(crate) code_storage: CodeBufferState,
    pub(crate) code_word_offset: usize,
    pub guest_start: u64,
    pub(crate) guest_base: u64,
    pub guest_end: u64,
    pub instruction_count: u16,
    pub(crate) exit_count: u16,
    pub cut_at_budget: bool,
    pub(crate) covered_ranges: Vec<GuestRange>,
    pub(crate) epilogue_offset: u32,
    pub(crate) entrypoints: Vec<EntrypointTemplate>,
    pub(crate) body_word_offset: u32,
    pub(crate) literal_pool_offset: Option<u32>,
    pub(crate) frame_bytes: u32,
    pub(crate) faults: Vec<CompiledFault>,
    pub(crate) atomic_slow_paths: Vec<AtomicSlowPath>,
    pub(crate) tso_patches: Vec<TsoPatch>,
    pub(crate) statepoints: Vec<CompiledStatepoint>,
    pub(crate) recovery_values: Vec<CompiledRecoveryValue>,
    pub(crate) flag_recipes: Vec<CompiledFlags>,
    pub(crate) recovery_immediates: Vec<RecoveryImmediate>,
    pub(crate) source_map: CompiledSourceMap,
    pub(crate) call_returns: Vec<CallReturnSite>,
    /// Whether a call of this unit pushes a host return address into its code
    /// onto the call/return stack.
    pub(crate) pushes_callret: bool,
    pub(crate) pending_links: Vec<PendingLink>,
    pub(crate) pending_indirect_call_ics: Vec<crate::link::PendingIndirectCallIc>,
    pub(crate) guest_address_relocations: Vec<GuestAddressRelocation>,
    pub(crate) template_address_relocations: Vec<TemplateAddressRelocation>,
    pub(crate) code_version: Option<CodeVersion>,
    pub(crate) cache_exportable: bool,
    pub(crate) has_x87_window: bool,
    pub(crate) split_plan: Option<SplitPlan>,
    pub(crate) published_exceptions: Option<ExceptionMetadata>,
}

impl Aarch64CompileOutput {
    #[must_use]
    pub fn code_words(&self) -> &[u32] {
        self.mapped_code.as_ref().map_or_else(
            || &self.code_words[self.code_word_offset..],
            MappedCode::words,
        )
    }

    #[must_use]
    pub fn source_map(&self) -> &CompiledSourceMap {
        &self.source_map
    }

    #[must_use]
    pub fn source_map_bytes(&self) -> usize {
        self.source_map.encoded_bytes()
    }

    #[must_use]
    pub fn recovery_metadata_size(&self) -> RecoveryMetadataSize {
        RecoveryMetadataSize {
            faults: core::mem::size_of_val(self.faults.as_slice()),
            atomic_slow_paths: core::mem::size_of_val(self.atomic_slow_paths.as_slice()),
            tso_patches: core::mem::size_of_val(self.tso_patches.as_slice()),
            statepoints: core::mem::size_of_val(self.statepoints.as_slice()),
            values: core::mem::size_of_val(self.recovery_values.as_slice()),
            flag_recipes: core::mem::size_of_val(self.flag_recipes.as_slice()),
            immediates: core::mem::size_of_val(self.recovery_immediates.as_slice()),
            source_map: self.source_map_bytes(),
            call_returns: core::mem::size_of_val(self.call_returns.as_slice()),
        }
    }

    #[must_use]
    pub fn statepoints(&self) -> &[CompiledStatepoint] {
        &self.statepoints
    }

    #[must_use]
    pub fn flag_recipes(&self) -> &[CompiledFlags] {
        &self.flag_recipes
    }

    #[must_use]
    pub const fn epilogue_offset(&self) -> u32 {
        self.epilogue_offset
    }

    /// Word offset where the guest instruction bodies start, i.e. the size of
    /// the entry prologue. Tools use it to account emitted code as prologue,
    /// body, and exit glue.
    #[must_use]
    pub const fn body_word_offset(&self) -> u32 {
        self.body_word_offset
    }

    #[must_use]
    pub const fn exit_count(&self) -> u16 {
        self.exit_count
    }

    /// Byte offset where fault-only atomic fallback code starts.
    ///
    /// Atomic fallbacks are emitted after all normal control-flow blocks. Tools
    /// can use this boundary to keep cold correctness code out of hot-path
    /// instruction-count comparisons.
    #[must_use]
    pub fn atomic_fallback_offset(&self) -> Option<u32> {
        self.atomic_slow_paths
            .iter()
            .filter_map(|path| match path.fallback {
                super::atomic::AtomicFallback::Redirect { entry_offset, .. } => Some(entry_offset),
                super::atomic::AtomicFallback::Emulate { .. } => None,
            })
            .min()
    }

    /// Byte offset where the cold constant pool starts, if one was emitted.
    ///
    /// Pooled immediates are data, not executed instructions. Tools should keep
    /// them out of hot-path instruction-count comparisons.
    #[must_use]
    pub const fn literal_pool_offset(&self) -> Option<u32> {
        self.literal_pool_offset
    }

    #[must_use]
    pub fn guest_address_relocations(&self) -> &[GuestAddressRelocation] {
        &self.guest_address_relocations
    }

    pub fn encode_cache_metadata(&self, image: CodeImage) -> Result<Vec<u8>, CacheMetadataError> {
        self.validate_image_addresses(image)?;
        let cached = CachedAarch64Output::from_output(self, image)?;
        let encoded = postcard::to_allocvec(&cached).map_err(CacheMetadataError::Codec)?;
        Ok(lz4_flex::block::compress_prepend_size(&encoded))
    }

    pub fn decode_cache_metadata(
        code_words: Vec<u32>,
        metadata: &[u8],
        image: CodeImage,
    ) -> Result<Self, CacheMetadataError> {
        if code_words.is_empty() {
            return Err(CacheMetadataError::InvalidMetadata);
        }
        let cached = CachedAarch64Output::decode(metadata, image)?;
        let code_storage = CodeBufferState::for_loaded_code(&code_words);
        let output = cached.into_output(code_words, code_storage);
        output.checked_for_image(image)
    }

    pub fn decode_mapped_cache_metadata(
        code: MappedCode,
        metadata: &[u8],
        image: CodeImage,
    ) -> Result<Self, CacheMetadataError> {
        if code.words().is_empty() {
            return Err(CacheMetadataError::InvalidMetadata);
        }
        let cached = CachedAarch64Output::decode(metadata, image)?;
        let code_storage = CodeBufferState::for_loaded_code(code.words());
        let mut output = cached.into_output(Vec::new(), code_storage);
        output.mapped_code = Some(code);
        output.checked_for_image(image)
    }

    pub fn encode_cache_artifact(&self, image: CodeImage) -> Result<Vec<u8>, CacheArtifactError> {
        self.cache_artifact(image)?
            .encode()
            .map_err(CacheArtifactError::Artifact)
    }

    pub fn cache_artifact(&self, image: CodeImage) -> Result<Aarch64Artifact, CacheMetadataError> {
        if !self.cache_exportable {
            return Err(CacheMetadataError::InvalidMetadata);
        }
        let metadata = self.encode_cache_metadata(image)?;
        let relocations = self
            .guest_address_relocations
            .iter()
            .map(|relocation| {
                let offset = image_offset(image.base, relocation.guest_address).ok_or(
                    CacheMetadataError::AddressOffsetOverflow(relocation.guest_address),
                )?;
                Ok(Relocation {
                    word_offset: relocation.word_offset,
                    register: relocation.register,
                    target: RelocationTarget::PrimaryImageOffset(offset),
                })
            })
            .collect::<Result<Vec<_>, CacheMetadataError>>()?;
        Ok(Aarch64Artifact {
            code_words: self.code_words().to_vec(),
            relocations,
            metadata,
        })
    }

    pub fn decode_cache_artifact(
        artifact: &[u8],
        image: CodeImage,
    ) -> Result<Self, CacheArtifactError> {
        let artifact = Aarch64Artifact::decode(artifact)?;
        let code_words = artifact.relocate(&RelocationBases::new(image.base, 0))?;
        Self::decode_cache_metadata(code_words, &artifact.metadata, image).map_err(Into::into)
    }

    fn checked_for_image(self, image: CodeImage) -> Result<Self, CacheMetadataError> {
        self.validate_code_offsets()?;
        self.validate_image_addresses(image)?;
        Ok(self)
    }

    fn validate_image_addresses(&self, image: CodeImage) -> Result<(), CacheMetadataError> {
        validate_range(image, self.guest_base, self.guest_end)?;
        if !image.contains(self.guest_start) {
            return Err(CacheMetadataError::AddressOutsideImage(self.guest_start));
        }
        for range in &self.covered_ranges {
            validate_range(image, range.start, range.end)?;
        }
        for entry in &self.entrypoints {
            validate_address(image, entry.guest_rip)?;
        }
        for fault in &self.faults {
            validate_address(image, fault.guest_ip())?;
        }
        for statepoint in &self.statepoints {
            validate_address(image, statepoint.guest_ip())?;
        }
        let mut source_map_count = 0_usize;
        for entry in &self.source_map {
            validate_address(image, entry.guest_ip())?;
            source_map_count += 1;
        }
        if source_map_count != self.source_map.len() {
            return Err(CacheMetadataError::InvalidMetadata);
        }
        for site in &self.call_returns {
            validate_address(image, site.guest_ip)?;
        }
        for link in &self.pending_links {
            validate_address(image, link.target_rip)?;
            validate_address(image, link.exit_rip)?;
        }
        for ic in &self.pending_indirect_call_ics {
            validate_address(image, ic.exit_rip)?;
        }
        if let Some(version) = &self.code_version {
            for range in version.ranges() {
                let end = range
                    .guest_start()
                    .checked_add(range.bytes().len() as u64)
                    .ok_or(CacheMetadataError::InvalidMetadata)?;
                validate_range(image, range.guest_start(), end)?;
            }
        }
        Ok(())
    }

    fn validate_code_offsets(&self) -> Result<(), CacheMetadataError> {
        let words = self.code_words();
        let code_bytes = words
            .len()
            .checked_mul(size_of::<u32>())
            .and_then(|bytes| u32::try_from(bytes).ok())
            .ok_or(CacheMetadataError::InvalidMetadata)?;
        let valid_entry_offset =
            |offset: u32| offset < code_bytes && offset.is_multiple_of(size_of::<u32>() as u32);
        if self.body_word_offset as usize > words.len()
            || self.epilogue_offset > code_bytes
            || self
                .literal_pool_offset
                .is_some_and(|offset| offset > code_bytes)
            || self.entrypoints.iter().any(|entry| {
                !valid_entry_offset(entry.dispatcher_offset)
                    || !valid_entry_offset(entry.linked_offset)
                    || !valid_entry_offset(entry.cache_offset)
            })
            || self
                .faults
                .iter()
                .any(|fault| fault.word_offset() as usize >= words.len())
            || self
                .statepoints
                .iter()
                .any(|statepoint| statepoint.word_offset() as usize >= words.len())
            || self
                .tso_patches
                .iter()
                .any(|patch| !patch.is_valid(words, self.epilogue_offset))
            || self.call_returns.iter().any(|site| {
                site.transfer_word_offset > site.word_offset
                    || site.word_offset as usize >= words.len()
            })
            || self
                .call_returns
                .windows(2)
                .any(|sites| sites[0].word_offset >= sites[1].transfer_word_offset)
            || self.pending_indirect_call_ics.iter().any(|ic| {
                !valid_entry_offset(ic.gate_offset)
                    || !valid_entry_offset(ic.specialize_offset)
                    || !valid_entry_offset(ic.specialize_bl_offset)
                    || !valid_entry_offset(ic.cache_probe_offset)
            })
        {
            return Err(CacheMetadataError::InvalidMetadata);
        }
        Ok(())
    }
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct GuestAddressRelocation {
    pub word_offset: u32,
    pub register: u8,
    pub guest_address: u64,
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub(crate) struct TemplateAddressRelocation {
    pub(crate) word_offset: u32,
    pub(crate) register: u8,
    pub(crate) guest_address: u64,
    pub(crate) encoding_mask: u8,
}

impl TemplateAddressRelocation {
    fn write_rebased(
        self,
        words: &mut [u32],
        old_base: u64,
        new_base: u64,
    ) -> Result<Self, CacheMetadataError> {
        let guest_address = rebase_address(self.guest_address, old_base, new_base)?;
        let encoded = if self.encoding_mask == 0xf {
            super::abi::encode_u64_fixed(self.register, guest_address)
        } else {
            super::abi::encode_u64_compact(self.register, guest_address)
        };
        if encoded.mask() != self.encoding_mask {
            return Err(CacheMetadataError::InvalidMetadata);
        }
        let start = self.word_offset as usize;
        let end = start
            .checked_add(encoded.words().len())
            .filter(|end| *end <= words.len())
            .ok_or(CacheMetadataError::InvalidMetadata)?;
        words[start..end].copy_from_slice(encoded.words());
        Ok(Self {
            word_offset: self.word_offset,
            register: self.register,
            guest_address,
            encoding_mask: encoded.mask(),
        })
    }
}

#[cfg(test)]
mod relocation_tests {
    use super::*;

    #[test]
    fn relocation_writes_only_its_encoded_words() {
        for encoding_mask in [1, 0xf] {
            let relocation = TemplateAddressRelocation {
                word_offset: 1,
                register: 3,
                guest_address: 0x1010,
                encoding_mask,
            };
            let mut words = [0xdead_beef; 6];
            let updated = relocation
                .write_rebased(&mut words, 0x1000, 0x2000)
                .unwrap();
            let expected = if encoding_mask == 0xf {
                super::super::abi::encode_u64_fixed(3, 0x2010)
            } else {
                super::super::abi::encode_u64_compact(3, 0x2010)
            };
            let count = expected.words().len();
            assert_eq!(&words[1..1 + count], expected.words());
            assert_eq!(words[0], 0xdead_beef);
            assert!(words[1 + count..].iter().all(|&word| word == 0xdead_beef));
            assert_eq!(updated.guest_address, 0x2010);
            assert_eq!(updated.word_offset, relocation.word_offset);
            assert_eq!(updated.register, relocation.register);
            assert_eq!(updated.encoding_mask, relocation.encoding_mask);
        }
    }

    #[test]
    fn rejected_relocations_leave_code_unchanged() {
        for (word_offset, encoding_mask, old_base, new_base) in [
            (1, 1, 0x1000, 0x1_0000),
            (1, 1, 0x1001, 0x2000),
            (1, 1, 0xfff, u64::MAX),
            (u32::MAX, 1, 0x1000, 0x2000),
            (2, 0xf, 0x1000, 0x2000),
        ] {
            let relocation = TemplateAddressRelocation {
                word_offset,
                register: 3,
                guest_address: 0x1000,
                encoding_mask,
            };
            let mut words = [0xdead_beef; 5];
            assert!(
                relocation
                    .write_rebased(&mut words, old_base, new_base)
                    .is_err()
            );
            assert_eq!(words, [0xdead_beef; 5]);
        }
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) struct Aarch64CompileTemplate {
    code_words: Vec<u32>,
    relocations: Vec<TemplateAddressRelocation>,
    metadata: CachedAarch64Output,
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
struct CachedAarch64Output {
    image_base: u64,
    image_len: u64,
    guest_start: u64,
    guest_base: u64,
    guest_end: u64,
    instruction_count: u16,
    exit_count: u16,
    cut_at_budget: bool,
    covered_ranges: Vec<GuestRange>,
    epilogue_offset: u32,
    entrypoints: Vec<EntrypointTemplate>,
    body_word_offset: u32,
    literal_pool_offset: Option<u32>,
    frame_bytes: u32,
    faults: Vec<CompiledFault>,
    atomic_slow_paths: Vec<AtomicSlowPath>,
    tso_patches: Vec<TsoPatch>,
    statepoints: Vec<CompiledStatepoint>,
    recovery_values: Vec<CompiledRecoveryValue>,
    flag_recipes: Vec<CompiledFlags>,
    recovery_immediates: Vec<RecoveryImmediate>,
    source_map: CompiledSourceMap,
    call_returns: Vec<CallReturnSite>,
    pending_links: Vec<PendingLink>,
    pending_indirect_call_ics: Vec<crate::link::PendingIndirectCallIc>,
    code_version: Option<CodeVersion>,
    has_x87_window: bool,
}

impl CachedAarch64Output {
    fn from_output(
        output: &Aarch64CompileOutput,
        image: CodeImage,
    ) -> Result<Self, CacheMetadataError> {
        let image_len = image
            .end
            .checked_sub(image.base)
            .ok_or(CacheMetadataError::InvalidMetadata)?;
        let published = output.published_exceptions.as_ref();
        Ok(Self {
            image_base: image.base,
            image_len,
            guest_start: output.guest_start,
            guest_base: output.guest_base,
            guest_end: output.guest_end,
            instruction_count: output.instruction_count,
            exit_count: output.exit_count,
            cut_at_budget: output.cut_at_budget,
            covered_ranges: output.covered_ranges.clone(),
            epilogue_offset: output.epilogue_offset,
            entrypoints: output.entrypoints.clone(),
            body_word_offset: output.body_word_offset,
            literal_pool_offset: output.literal_pool_offset,
            frame_bytes: output.frame_bytes,
            faults: output.faults.clone(),
            atomic_slow_paths: output.atomic_slow_paths.clone(),
            tso_patches: output.tso_patches.clone(),
            statepoints: output.statepoints.clone(),
            call_returns: output.call_returns.clone(),
            recovery_values: published.map_or_else(
                || output.recovery_values.clone(),
                |metadata| metadata.recovery.recovery_values_vec(),
            ),
            flag_recipes: published.map_or_else(
                || output.flag_recipes.clone(),
                |metadata| metadata.recovery.flag_recipes_vec(),
            ),
            recovery_immediates: published.map_or_else(
                || output.recovery_immediates.clone(),
                |metadata| metadata.recovery.recovery_immediates_vec(),
            ),
            source_map: published.map_or_else(
                || output.source_map.clone(),
                |metadata| metadata.recovery.to_owned_source_map(),
            ),
            pending_links: output.pending_links.clone(),
            pending_indirect_call_ics: output.pending_indirect_call_ics.clone(),
            code_version: output.code_version.clone(),
            has_x87_window: output.has_x87_window,
        })
    }

    fn decode(metadata: &[u8], image: CodeImage) -> Result<Self, CacheMetadataError> {
        const MAX_CACHE_METADATA_BYTES: usize = 64 * 1024 * 1024;
        if metadata.len() < 4 {
            return Err(CacheMetadataError::InvalidMetadata);
        }
        let uncompressed_len =
            u32::from_le_bytes([metadata[0], metadata[1], metadata[2], metadata[3]]) as usize;
        if uncompressed_len > MAX_CACHE_METADATA_BYTES {
            return Err(CacheMetadataError::InvalidMetadata);
        }
        let raw = lz4_flex::block::decompress(&metadata[4..], uncompressed_len)
            .map_err(|_| CacheMetadataError::InvalidMetadata)?;
        let cached: Self = postcard::from_bytes(&raw).map_err(CacheMetadataError::Codec)?;
        cached.rebased(image)
    }

    fn rebased(mut self, image: CodeImage) -> Result<Self, CacheMetadataError> {
        if image.end.checked_sub(image.base) != Some(self.image_len) {
            return Err(CacheMetadataError::ImageSizeMismatch);
        }
        let old_base = self.image_base;
        let new_base = image.base;
        self.guest_start = rebase_address(self.guest_start, old_base, new_base)?;
        self.guest_base = rebase_address(self.guest_base, old_base, new_base)?;
        self.guest_end = rebase_address(self.guest_end, old_base, new_base)?;
        for range in &mut self.covered_ranges {
            range.start = rebase_address(range.start, old_base, new_base)?;
            range.end = rebase_address(range.end, old_base, new_base)?;
        }
        for entry in &mut self.entrypoints {
            entry.guest_rip = rebase_address(entry.guest_rip, old_base, new_base)?;
        }
        if self
            .faults
            .iter_mut()
            .any(|fault| !fault.rebase_guest(old_base, new_base))
            || self
                .statepoints
                .iter_mut()
                .any(|statepoint| !statepoint.rebase_guest(old_base, new_base))
            || !self.source_map.rebase_guest(old_base, new_base)
        {
            return Err(CacheMetadataError::InvalidMetadata);
        }
        for link in &mut self.pending_links {
            link.target_rip = rebase_address(link.target_rip, old_base, new_base)?;
            link.exit_rip = rebase_address(link.exit_rip, old_base, new_base)?;
        }
        for ic in &mut self.pending_indirect_call_ics {
            ic.exit_rip = rebase_address(ic.exit_rip, old_base, new_base)?;
        }
        for site in &mut self.call_returns {
            site.guest_ip = rebase_address(site.guest_ip, old_base, new_base)?;
        }
        if self
            .code_version
            .as_mut()
            .is_some_and(|version| !version.rebase_guest(old_base, new_base))
        {
            return Err(CacheMetadataError::InvalidMetadata);
        }
        self.image_base = new_base;
        Ok(self)
    }

    fn into_output(
        self,
        code_words: Vec<u32>,
        code_storage: CodeBufferState,
    ) -> Aarch64CompileOutput {
        Aarch64CompileOutput {
            code_words,
            mapped_code: None,
            code_storage,
            code_word_offset: 0,
            guest_start: self.guest_start,
            guest_base: self.guest_base,
            guest_end: self.guest_end,
            instruction_count: self.instruction_count,
            exit_count: self.exit_count,
            cut_at_budget: self.cut_at_budget,
            covered_ranges: self.covered_ranges,
            epilogue_offset: self.epilogue_offset,
            entrypoints: self.entrypoints,
            body_word_offset: self.body_word_offset,
            literal_pool_offset: self.literal_pool_offset,
            frame_bytes: self.frame_bytes,
            faults: self.faults,
            atomic_slow_paths: self.atomic_slow_paths,
            tso_patches: self.tso_patches,
            statepoints: self.statepoints,
            recovery_values: self.recovery_values,
            flag_recipes: self.flag_recipes,
            recovery_immediates: self.recovery_immediates,
            source_map: self.source_map,
            call_returns: self.call_returns,
            // A cached artifact does not record its pushes; assume it has some.
            pushes_callret: true,
            pending_links: self.pending_links,
            pending_indirect_call_ics: self.pending_indirect_call_ics,
            guest_address_relocations: Vec::new(),
            template_address_relocations: Vec::new(),
            code_version: self.code_version,
            cache_exportable: true,
            has_x87_window: self.has_x87_window,
            split_plan: None,
            published_exceptions: None,
        }
    }
}

impl Aarch64CompileTemplate {
    pub(crate) fn new(
        output: &Aarch64CompileOutput,
        image: CodeImage,
    ) -> Result<Self, CacheMetadataError> {
        if output.template_address_relocations.is_empty() {
            return Err(CacheMetadataError::InvalidMetadata);
        }
        output.validate_image_addresses(image)?;
        for relocation in &output.template_address_relocations {
            if !image.contains(relocation.guest_address) {
                return Err(CacheMetadataError::AddressOutsideImage(
                    relocation.guest_address,
                ));
            }
        }
        Ok(Self {
            code_words: output.code_words().to_vec(),
            relocations: output.template_address_relocations.clone(),
            metadata: CachedAarch64Output::from_output(output, image)?,
        })
    }

    pub(crate) fn instantiate(
        &self,
        image: CodeImage,
    ) -> Result<Aarch64CompileOutput, CacheMetadataError> {
        let old_base = self.metadata.image_base;
        let mut code_words = self.code_words.clone();
        let mut relocations = Vec::with_capacity(self.relocations.len());
        for relocation in &self.relocations {
            relocations.push(relocation.write_rebased(&mut code_words, old_base, image.base)?);
        }
        let metadata = self.metadata.clone().rebased(image)?;
        let code_storage = CodeBufferState::for_loaded_code(&code_words);
        let mut output = metadata.into_output(code_words, code_storage);
        output.template_address_relocations = relocations;
        output.cache_exportable = false;
        output.checked_for_image(image)
    }
}

#[derive(Debug)]
pub enum CacheMetadataError {
    Codec(postcard::Error),
    AddressOutsideImage(u64),
    AddressOffsetOverflow(u64),
    ImageSizeMismatch,
    InvalidMetadata,
}

impl core::fmt::Display for CacheMetadataError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Codec(error) => write!(f, "cache metadata codec failed: {error}"),
            Self::AddressOutsideImage(address) => {
                write!(
                    f,
                    "cache metadata address {address:#x} is outside its image"
                )
            }
            Self::AddressOffsetOverflow(address) => {
                write!(
                    f,
                    "cache address {address:#x} is too far from its image base"
                )
            }
            Self::ImageSizeMismatch => f.write_str("cache metadata image size changed"),
            Self::InvalidMetadata => f.write_str("cache metadata is invalid"),
        }
    }
}

impl core::error::Error for CacheMetadataError {}

#[derive(Debug)]
pub enum CacheArtifactError {
    Artifact(ArtifactError),
    Metadata(CacheMetadataError),
}

impl core::fmt::Display for CacheArtifactError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Artifact(error) => write!(f, "cache artifact is invalid: {error}"),
            Self::Metadata(error) => write!(f, "cache artifact metadata is invalid: {error}"),
        }
    }
}

impl core::error::Error for CacheArtifactError {}

impl From<ArtifactError> for CacheArtifactError {
    fn from(error: ArtifactError) -> Self {
        Self::Artifact(error)
    }
}

impl From<CacheMetadataError> for CacheArtifactError {
    fn from(error: CacheMetadataError) -> Self {
        Self::Metadata(error)
    }
}

fn validate_address(image: CodeImage, address: u64) -> Result<(), CacheMetadataError> {
    if image.contains(address) {
        Ok(())
    } else {
        Err(CacheMetadataError::AddressOutsideImage(address))
    }
}

fn image_offset(base: u64, address: u64) -> Option<i64> {
    i64::try_from(i128::from(address) - i128::from(base)).ok()
}

fn validate_range(image: CodeImage, start: u64, end: u64) -> Result<(), CacheMetadataError> {
    if start < end && start >= image.base && end <= image.end {
        Ok(())
    } else {
        Err(CacheMetadataError::InvalidMetadata)
    }
}

fn rebase_address(address: u64, old_base: u64, new_base: u64) -> Result<u64, CacheMetadataError> {
    address
        .checked_sub(old_base)
        .and_then(|offset| new_base.checked_add(offset))
        .ok_or(CacheMetadataError::InvalidMetadata)
}

#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
pub struct RecoveryMetadataSize {
    pub faults: usize,
    pub atomic_slow_paths: usize,
    pub tso_patches: usize,
    pub statepoints: usize,
    pub values: usize,
    pub flag_recipes: usize,
    pub immediates: usize,
    pub source_map: usize,
    pub call_returns: usize,
}

impl RecoveryMetadataSize {
    #[must_use]
    pub fn total(self) -> usize {
        self.faults
            .saturating_add(self.atomic_slow_paths)
            .saturating_add(self.tso_patches)
            .saturating_add(self.statepoints)
            .saturating_add(self.values)
            .saturating_add(self.flag_recipes)
            .saturating_add(self.immediates)
            .saturating_add(self.source_map)
            .saturating_add(self.call_returns)
    }
}

impl CompileOutput for Aarch64CompileOutput {
    #[inline]
    fn code_words(&self) -> &[u32] {
        self.code_words()
    }

    #[inline]
    fn guest_start(&self) -> u64 {
        self.guest_start
    }

    #[inline]
    fn guest_end(&self) -> u64 {
        self.guest_end
    }

    #[inline]
    fn instruction_count(&self) -> u16 {
        self.instruction_count
    }

    #[inline]
    fn cut_at_budget(&self) -> bool {
        self.cut_at_budget
    }

    #[inline]
    fn entrypoints(&self) -> &[EntrypointTemplate] {
        &self.entrypoints
    }

    #[inline]
    fn cache_exportable(&self) -> bool {
        self.cache_exportable
    }

    #[inline]
    fn code_version(&self) -> Option<&CodeVersion> {
        self.code_version.as_ref()
    }

    #[inline]
    fn covered_ranges(&self) -> &[GuestRange] {
        &self.covered_ranges
    }

    #[inline]
    fn pushes_callret(&self) -> bool {
        self.pushes_callret
    }

    #[inline]
    fn epilogue_offset(&self) -> u32 {
        self.epilogue_offset
    }

    #[inline]
    fn split_code_offset(&self) -> Option<u32> {
        if self.mapped_code.is_some() {
            return None;
        }
        self.split_plan.as_ref().map(|plan| plan.split_offset)
    }

    #[inline]
    fn relocate_split_code(
        &self,
        hot_dst: &mut [u32],
        cold_dst: &mut [u32],
        gap_bytes: u32,
    ) -> bool {
        let Some(plan) = self.split_plan.as_ref() else {
            return false;
        };
        plan.apply(hot_dst, cold_dst, gap_bytes)
    }
}
