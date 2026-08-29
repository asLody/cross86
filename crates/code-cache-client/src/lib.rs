//! Runtime adapter for the cross86 compiled-artifact cache service.

#![cfg_attr(not(feature = "std"), no_std)]
#![forbid(unsafe_op_in_unsafe_fn)]
#![allow(missing_docs)]

extern crate alloc;

mod client;

#[cfg(all(feature = "std", unix))]
mod unix;

pub use client::{ArtifactConnector, ClientArtifactCache, ConnectorArtifact};
#[cfg(all(feature = "std", unix))]
pub use unix::UnixArtifactCache;
