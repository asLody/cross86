use core::fmt;

const KEY_DOMAIN: &[u8] = b"cross86-artifact-key-v1\0";
const SHARED_ENTRY_DOMAIN: &[u8] = b"cross86-shared-entry-v1\0";
const NAMESPACE_DOMAIN: &[u8] = b"cross86-artifact-namespace-v1\0";

/// One 256-bit content digest used by the cache protocol.
#[derive(Copy, Clone, Eq, Hash, Ord, PartialEq, PartialOrd)]
#[repr(transparent)]
pub struct Digest([u8; Self::LEN]);

impl Digest {
    pub const LEN: usize = 32;
    pub const ZERO: Self = Self([0; Self::LEN]);

    #[must_use]
    pub const fn new(bytes: [u8; Self::LEN]) -> Self {
        Self(bytes)
    }

    #[must_use]
    pub fn hash(bytes: &[u8]) -> Self {
        Self(*blake3::hash(bytes).as_bytes())
    }

    #[must_use]
    pub fn hash_parts(parts: &[&[u8]]) -> Self {
        let mut hasher = blake3::Hasher::new();
        for part in parts {
            hasher.update(part);
        }
        Self(*hasher.finalize().as_bytes())
    }

    #[must_use]
    pub const fn as_bytes(&self) -> &[u8; Self::LEN] {
        &self.0
    }

    #[must_use]
    pub fn to_hex(self) -> [u8; Self::LEN * 2] {
        const HEX: &[u8; 16] = b"0123456789abcdef";
        let mut output = [0; Self::LEN * 2];
        let mut index = 0;
        while index < Self::LEN {
            let byte = self.0[index];
            output[index * 2] = HEX[(byte >> 4) as usize];
            output[index * 2 + 1] = HEX[(byte & 0xf) as usize];
            index += 1;
        }
        output
    }
}

impl fmt::Debug for Digest {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let hex = self.to_hex();
        let text = core::str::from_utf8(&hex).map_err(|_| fmt::Error)?;
        f.debug_tuple("Digest").field(&text).finish()
    }
}

/// x86 execution mode encoded in an artifact key.
#[derive(Copy, Clone, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
#[repr(u8)]
pub enum GuestMode {
    X86 = 1,
    X86_64 = 2,
}

#[derive(Copy, Clone, Debug, Eq, Hash, PartialEq)]
#[repr(u8)]
pub enum ArtifactCodeValidation {
    None = 0,
    Entry = 1,
}

impl ArtifactCodeValidation {
    fn decode(raw: u8) -> Option<Self> {
        match raw {
            0 => Some(Self::None),
            1 => Some(Self::Entry),
            _ => None,
        }
    }
}

#[derive(Copy, Clone, Debug, Eq, Hash, PartialEq)]
#[repr(u8)]
pub enum ArtifactExecutionExtent {
    Block = 0,
    Instruction = 1,
}

impl ArtifactExecutionExtent {
    fn decode(raw: u8) -> Option<Self> {
        match raw {
            0 => Some(Self::Block),
            1 => Some(Self::Instruction),
            _ => None,
        }
    }
}

/// Frontend and runtime policy that can change generated code for an image.
#[derive(Copy, Clone, Debug, Eq, Hash, PartialEq)]
pub struct ArtifactDomainKey {
    pub environment: u32,
    pub extent: ArtifactExecutionExtent,
    pub backend_profile: u64,
    pub guest_profile: u64,
}

impl ArtifactDomainKey {
    pub const ENCODED_LEN: usize = 4 + 1 + 8 + 8;

    fn encode_into(self, output: &mut [u8]) {
        output[..4].copy_from_slice(&self.environment.to_le_bytes());
        output[4] = self.extent as u8;
        output[5..13].copy_from_slice(&self.backend_profile.to_le_bytes());
        output[13..21].copy_from_slice(&self.guest_profile.to_le_bytes());
    }

    fn decode(bytes: &[u8]) -> Option<Self> {
        if bytes.len() != Self::ENCODED_LEN {
            return None;
        }
        Some(Self {
            environment: u32::from_le_bytes(bytes[..4].try_into().ok()?),
            extent: ArtifactExecutionExtent::decode(bytes[4])?,
            backend_profile: u64::from_le_bytes(bytes[5..13].try_into().ok()?),
            guest_profile: u64::from_le_bytes(bytes[13..21].try_into().ok()?),
        })
    }
}

#[derive(Copy, Clone, Debug, Eq, Hash, PartialEq)]
pub struct ArtifactCompileKey {
    pub domain: ArtifactDomainKey,
    pub context: u64,
    pub instruction_limit: u16,
    pub block_limit: u16,
    pub single_instruction: bool,
    pub record_source_map: bool,
    pub code_validation: ArtifactCodeValidation,
}

impl ArtifactCompileKey {
    pub const ENCODED_LEN: usize = ArtifactDomainKey::ENCODED_LEN + 8 + 2 + 2 + 1 + 1 + 1;

    fn encode_into(self, output: &mut [u8]) {
        self.domain
            .encode_into(&mut output[..ArtifactDomainKey::ENCODED_LEN]);
        let offset = ArtifactDomainKey::ENCODED_LEN;
        output[offset..offset + 8].copy_from_slice(&self.context.to_le_bytes());
        output[offset + 8..offset + 10].copy_from_slice(&self.instruction_limit.to_le_bytes());
        output[offset + 10..offset + 12].copy_from_slice(&self.block_limit.to_le_bytes());
        output[offset + 12] = u8::from(self.single_instruction);
        output[offset + 13] = u8::from(self.record_source_map);
        output[offset + 14] = self.code_validation as u8;
    }

    fn decode(bytes: &[u8]) -> Option<Self> {
        if bytes.len() != Self::ENCODED_LEN {
            return None;
        }
        let domain = ArtifactDomainKey::decode(&bytes[..ArtifactDomainKey::ENCODED_LEN])?;
        let offset = ArtifactDomainKey::ENCODED_LEN;
        let context = u64::from_le_bytes(bytes[offset..offset + 8].try_into().ok()?);
        let instruction_limit = u16::from_le_bytes(bytes[offset + 8..offset + 10].try_into().ok()?);
        let block_limit = u16::from_le_bytes(bytes[offset + 10..offset + 12].try_into().ok()?);
        let single_instruction = match bytes[offset + 12] {
            0 => false,
            1 => true,
            _ => return None,
        };
        let record_source_map = match bytes[offset + 13] {
            0 => false,
            1 => true,
            _ => return None,
        };
        let code_validation = ArtifactCodeValidation::decode(bytes[offset + 14])?;
        Some(Self {
            domain,
            context,
            instruction_limit,
            block_limit,
            single_instruction,
            record_source_map,
            code_validation,
        })
    }
}

impl GuestMode {
    fn decode(raw: u8) -> Option<Self> {
        match raw {
            1 => Some(Self::X86),
            2 => Some(Self::X86_64),
            _ => None,
        }
    }
}

/// Compatibility namespace shared by every artifact produced by one backend profile.
#[derive(Copy, Clone, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct ArtifactNamespace {
    pub engine_build: Digest,
    pub backend_abi: Digest,
    pub translation_profile: Digest,
    pub required_host_features: u64,
    pub guest_mode: GuestMode,
}

impl ArtifactNamespace {
    pub const ENCODED_LEN: usize = Digest::LEN * 3 + 8 + 1;

    #[must_use]
    pub fn digest(self) -> Digest {
        let mut hasher = blake3::Hasher::new();
        hasher.update(NAMESPACE_DOMAIN);
        hasher.update(&self.encode());
        Digest::new(*hasher.finalize().as_bytes())
    }

    #[must_use]
    pub fn encode(self) -> [u8; Self::ENCODED_LEN] {
        let mut output = [0; Self::ENCODED_LEN];
        let mut offset = 0;
        put_digest(&mut output, &mut offset, self.engine_build);
        put_digest(&mut output, &mut offset, self.backend_abi);
        put_digest(&mut output, &mut offset, self.translation_profile);
        output[offset..offset + 8].copy_from_slice(&self.required_host_features.to_le_bytes());
        offset += 8;
        output[offset] = self.guest_mode as u8;
        output
    }

    pub fn decode(bytes: &[u8]) -> Option<Self> {
        if bytes.len() != Self::ENCODED_LEN {
            return None;
        }
        let mut offset = 0;
        let engine_build = take_digest(bytes, &mut offset)?;
        let backend_abi = take_digest(bytes, &mut offset)?;
        let translation_profile = take_digest(bytes, &mut offset)?;
        let required_host_features = take_u64(bytes, &mut offset)?;
        let guest_mode = GuestMode::decode(*bytes.get(offset)?)?;
        Some(Self {
            engine_build,
            backend_abi,
            translation_profile,
            required_host_features,
            guest_mode,
        })
    }
}

/// Address-independent identity of one translated guest entry.
#[derive(Copy, Clone, Debug, Eq, Hash, PartialEq)]
pub struct ArtifactKey {
    pub namespace: ArtifactNamespace,
    pub image: Digest,
    pub entry_rva: u64,
    pub compile: ArtifactCompileKey,
    pub guest_code: Digest,
    pub guest_len: u32,
}

impl ArtifactKey {
    pub const ENCODED_LEN: usize =
        ArtifactNamespace::ENCODED_LEN + Digest::LEN * 2 + 8 + ArtifactCompileKey::ENCODED_LEN + 4;

    #[must_use]
    pub fn digest(self) -> Digest {
        let mut hasher = blake3::Hasher::new();
        hasher.update(KEY_DOMAIN);
        hasher.update(&self.encode());
        Digest::new(*hasher.finalize().as_bytes())
    }

    /// Key for a table already partitioned by namespace and executable image.
    #[must_use]
    pub fn shared_entry_digest(self) -> Digest {
        let mut compile = [0; ArtifactCompileKey::ENCODED_LEN];
        self.compile.encode_into(&mut compile);
        let mut hasher = blake3::Hasher::new();
        hasher.update(SHARED_ENTRY_DOMAIN);
        hasher.update(&self.entry_rva.to_le_bytes());
        hasher.update(&compile);
        hasher.update(self.guest_code.as_bytes());
        hasher.update(&self.guest_len.to_le_bytes());
        Digest::new(*hasher.finalize().as_bytes())
    }

    #[must_use]
    pub fn encode(self) -> [u8; Self::ENCODED_LEN] {
        let mut output = [0; Self::ENCODED_LEN];
        let mut offset = 0;
        let namespace = self.namespace.encode();
        output[..namespace.len()].copy_from_slice(&namespace);
        offset += namespace.len();
        put_digest(&mut output, &mut offset, self.image);
        output[offset..offset + 8].copy_from_slice(&self.entry_rva.to_le_bytes());
        offset += 8;
        self.compile
            .encode_into(&mut output[offset..offset + ArtifactCompileKey::ENCODED_LEN]);
        offset += ArtifactCompileKey::ENCODED_LEN;
        put_digest(&mut output, &mut offset, self.guest_code);
        output[offset..offset + 4].copy_from_slice(&self.guest_len.to_le_bytes());
        output
    }

    pub fn decode(bytes: &[u8]) -> Option<Self> {
        if bytes.len() != Self::ENCODED_LEN {
            return None;
        }
        let namespace = ArtifactNamespace::decode(&bytes[..ArtifactNamespace::ENCODED_LEN])?;
        let mut offset = ArtifactNamespace::ENCODED_LEN;
        let image = take_digest(bytes, &mut offset)?;
        let entry_rva = take_u64(bytes, &mut offset)?;
        let compile = ArtifactCompileKey::decode(
            bytes.get(offset..offset + ArtifactCompileKey::ENCODED_LEN)?,
        )?;
        offset += ArtifactCompileKey::ENCODED_LEN;
        let guest_code = take_digest(bytes, &mut offset)?;
        let guest_len = take_u32(bytes, &mut offset)?;
        Some(Self {
            namespace,
            image,
            entry_rva,
            compile,
            guest_code,
            guest_len,
        })
    }
}

fn put_digest(output: &mut [u8], offset: &mut usize, digest: Digest) {
    output[*offset..*offset + Digest::LEN].copy_from_slice(digest.as_bytes());
    *offset += Digest::LEN;
}

fn take_digest(input: &[u8], offset: &mut usize) -> Option<Digest> {
    let end = offset.checked_add(Digest::LEN)?;
    let bytes = input.get(*offset..end)?.try_into().ok()?;
    *offset = end;
    Some(Digest::new(bytes))
}

fn take_u64(input: &[u8], offset: &mut usize) -> Option<u64> {
    let end = offset.checked_add(8)?;
    let bytes = input.get(*offset..end)?.try_into().ok()?;
    *offset = end;
    Some(u64::from_le_bytes(bytes))
}

fn take_u32(input: &[u8], offset: &mut usize) -> Option<u32> {
    let end = offset.checked_add(4)?;
    let bytes = input.get(*offset..end)?.try_into().ok()?;
    *offset = end;
    Some(u32::from_le_bytes(bytes))
}

#[cfg(test)]
pub(crate) fn test_artifact_key(namespace_seed: &[u8], key_seed: &[u8]) -> ArtifactKey {
    let guest_code = Digest::hash(key_seed);
    ArtifactKey {
        namespace: ArtifactNamespace {
            engine_build: Digest::hash(namespace_seed),
            backend_abi: Digest::hash(b"test-backend"),
            translation_profile: Digest::hash(b"test-profile"),
            required_host_features: 0,
            guest_mode: GuestMode::X86_64,
        },
        image: Digest::hash(b"test-image"),
        entry_rva: u64::from_le_bytes(guest_code.as_bytes()[..8].try_into().unwrap_or([0; 8])),
        compile: ArtifactCompileKey {
            domain: ArtifactDomainKey {
                environment: u32::from_le_bytes(*b"TEST"),
                extent: ArtifactExecutionExtent::Block,
                backend_profile: 0,
                guest_profile: 0,
            },
            context: 0,
            instruction_limit: 1,
            block_limit: 1,
            single_instruction: false,
            record_source_map: false,
            code_validation: ArtifactCodeValidation::None,
        },
        guest_code,
        guest_len: 1,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_key() -> ArtifactKey {
        ArtifactKey {
            namespace: ArtifactNamespace {
                engine_build: Digest::hash(b"build"),
                backend_abi: Digest::hash(b"abi"),
                translation_profile: Digest::hash(b"profile"),
                required_host_features: 0x1234,
                guest_mode: GuestMode::X86_64,
            },
            image: Digest::hash(b"image"),
            entry_rva: 0x5678,
            compile: ArtifactCompileKey {
                domain: ArtifactDomainKey {
                    environment: u32::from_le_bytes(*b"WINE"),
                    extent: ArtifactExecutionExtent::Block,
                    backend_profile: 7,
                    guest_profile: 9,
                },
                context: 3,
                instruction_limit: 5000,
                block_limit: 256,
                single_instruction: false,
                record_source_map: true,
                code_validation: ArtifactCodeValidation::None,
            },
            guest_code: Digest::hash(b"guest code"),
            guest_len: 42,
        }
    }

    #[test]
    fn artifact_key_round_trips() {
        let key = sample_key();
        assert_eq!(ArtifactKey::decode(&key.encode()), Some(key));
    }

    #[test]
    fn key_digest_changes_with_semantic_inputs() {
        let key = sample_key();
        let mut changed = key;
        changed.entry_rva += 1;
        assert_ne!(key.digest(), changed.digest());
        changed = key;
        changed.namespace.required_host_features ^= 1;
        assert_ne!(key.digest(), changed.digest());
        changed = key;
        changed.guest_code = Digest::hash(b"other code");
        assert_ne!(key.digest(), changed.digest());
        changed = key;
        changed.compile.context += 1;
        assert_ne!(key.digest(), changed.digest());
        changed = key;
        changed.compile.record_source_map = !changed.compile.record_source_map;
        assert_ne!(key.digest(), changed.digest());
        changed = key;
        changed.compile.domain.environment ^= 1;
        assert_ne!(key.digest(), changed.digest());
    }

    #[test]
    fn shared_entry_key_uses_only_fields_inside_the_image_partition() {
        let key = sample_key();
        let mut changed = key;
        changed.namespace.engine_build = Digest::hash(b"other build");
        changed.image = Digest::hash(b"other image");
        assert_eq!(key.shared_entry_digest(), changed.shared_entry_digest());

        changed = key;
        changed.entry_rva += 1;
        assert_ne!(key.shared_entry_digest(), changed.shared_entry_digest());
        changed = key;
        changed.compile.context += 1;
        assert_ne!(key.shared_entry_digest(), changed.shared_entry_digest());
        changed = key;
        changed.guest_code = Digest::hash(b"other code");
        assert_ne!(key.shared_entry_digest(), changed.shared_entry_digest());
    }

    #[test]
    fn key_decoder_rejects_unknown_mode_and_wrong_length() {
        let key = sample_key();
        let mut encoded = key.encode();
        encoded[ArtifactNamespace::ENCODED_LEN - 1] = 0xff;
        assert_eq!(ArtifactKey::decode(&encoded), None);
        encoded = key.encode();
        let compile = ArtifactNamespace::ENCODED_LEN + Digest::LEN + 8;
        encoded[compile + ArtifactDomainKey::ENCODED_LEN + 13] = 2;
        assert_eq!(ArtifactKey::decode(&encoded), None);
        encoded = key.encode();
        encoded[compile + 4] = 0xff;
        assert_eq!(ArtifactKey::decode(&encoded), None);
        assert_eq!(ArtifactKey::decode(&encoded[..encoded.len() - 1]), None);
    }
}
