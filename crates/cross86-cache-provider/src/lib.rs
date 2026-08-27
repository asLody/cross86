//! Runtime adapter for the cross86 compiled-artifact cache service.

#![forbid(unsafe_op_in_unsafe_fn)]
#![allow(missing_docs)]

#[cfg(unix)]
mod unix;

#[cfg(unix)]
pub use unix::UnixArtifactCache;
