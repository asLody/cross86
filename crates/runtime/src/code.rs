//! Published-code metadata, allocation, and patching contracts.

pub use crate::backend::{EntrypointAccess, EntrypointTemplate};
pub use crate::block::{
    BlockBudget, CodeRange, CodeVersion, CompiledBlock, CompiledUnit, HostBlockId,
    JIT_CALL_THUNK_DATA_OFFSET, JIT_CALL_THUNK_DATA_SIZE, JIT_CALL_THUNK_TARGET_OFFSET,
    JIT_LINK_EXIT_PTR_TAG, JIT_MISS_CALL_TOKEN, JIT_MISS_INDIRECT_TOKEN, JIT_MISS_RETURN_TOKEN,
    PublishedCodeLayout,
};
pub use crate::code_heap::{
    CodeHeap, CodeHeapConfig, CodeHeapEntry, CodeHeapError, CodeHeapPlatform, CodePatchWord,
    CodeRegionStubPool, DEFAULT_ENTRY_ALIGN_BYTES, DEFAULT_INITIAL_CAPACITY_BYTES,
    DEFAULT_MAX_CAPACITY_BYTES, SPLIT_SLAB_BYTES, patch_code_pair, patch_code_u64, patch_code_word,
    patch_code_words,
};
pub use crate::code_owner::{MappedCode, MappedCodeOwner, MappedCodeOwnership};
pub use crate::code_pos::{CodeOffset, HostAddr, PcRelSpace};
