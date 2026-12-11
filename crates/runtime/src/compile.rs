//! Backend-neutral compilation contracts.

pub use crate::backend::{
    CodeImage, CodeImageId, CodeSource, CodeValidation, CompileOutput, CompileRequest, Compiler,
    MemoryOrderOverride, StaticTarget, TranslationContext,
};
pub use crate::block::GuestRange;
