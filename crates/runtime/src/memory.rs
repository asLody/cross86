//! Guest memory and self-modifying-code contracts.

pub use crate::backend::{ExecutableRange, FrontendMemoryError, MemoryPerms, SmcWriteAlias};
pub use crate::block::GuestRange;
pub use crate::smc::{SmcPageProtection, SmcPlatform, SmcTracker};
