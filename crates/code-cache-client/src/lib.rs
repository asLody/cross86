#![cfg_attr(not(test), no_std)]
#![forbid(unsafe_op_in_unsafe_fn)]
#![allow(missing_docs)]

extern crate alloc;

mod client;

pub use client::{ArtifactConnector, ClientArtifactCache, ConnectorArtifact};
