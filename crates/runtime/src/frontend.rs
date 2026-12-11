//! Frontend contracts for guest code, thread state, and execution domains.

pub use crate::backend::{
    CacheDomain, EnvironmentId, ExecutionExtent, Frontend, FrontendThread, GuestMode,
    NativeTransfer, SegmentDescriptor,
};
