use crate::backend::CacheDomain;
use crate::block::BlockBudget;
use crate::cache::CacheConfig;
use crate::smc::SmcPlatform;

#[derive(Copy, Clone, Debug)]
pub struct EngineConfig {
    pub(super) domain: CacheDomain,
    pub(super) cache: CacheConfig,
    pub(super) block_budget: BlockBudget,
    pub(super) large_executable_entry_budget: bool,
    pub(super) max_cached_units: Option<usize>,
    pub(super) block_link_enabled: bool,
    pub(super) smc_platform: Option<SmcPlatform>,
}

impl PartialEq for EngineConfig {
    fn eq(&self, other: &Self) -> bool {
        self.domain == other.domain
            && self.cache == other.cache
            && self.block_budget == other.block_budget
            && self.large_executable_entry_budget == other.large_executable_entry_budget
            && self.max_cached_units == other.max_cached_units
            && self.block_link_enabled == other.block_link_enabled
    }
}

impl Eq for EngineConfig {}

impl Default for EngineConfig {
    #[inline]
    fn default() -> Self {
        Self {
            domain: CacheDomain::default(),
            cache: CacheConfig::default(),
            block_budget: BlockBudget::DEFAULT,
            large_executable_entry_budget: true,
            max_cached_units: None,
            block_link_enabled: true,
            smc_platform: None,
        }
    }
}

impl EngineConfig {
    #[must_use]
    #[inline]
    pub const fn with_domain(mut self, domain: CacheDomain) -> Self {
        self.domain = domain;
        self
    }

    #[must_use]
    #[inline]
    pub const fn with_cache(mut self, cache: CacheConfig) -> Self {
        self.cache = cache;
        self
    }

    #[must_use]
    #[inline]
    pub const fn with_block_budget(mut self, block_budget: BlockBudget) -> Self {
        self.block_budget = block_budget;
        self
    }

    #[must_use]
    #[inline]
    pub const fn with_large_executable_entry_budget(mut self, enabled: bool) -> Self {
        self.large_executable_entry_budget = enabled;
        self
    }

    #[must_use]
    #[inline]
    pub const fn with_max_cached_units(mut self, units: Option<usize>) -> Self {
        self.max_cached_units = units;
        self
    }

    #[must_use]
    #[inline]
    pub const fn with_block_linking(mut self, enabled: bool) -> Self {
        self.block_link_enabled = enabled;
        self
    }

    #[must_use]
    #[inline]
    pub const fn with_smc_platform(mut self, platform: SmcPlatform) -> Self {
        self.smc_platform = Some(platform);
        self
    }

    #[must_use]
    #[inline]
    pub const fn domain(&self) -> CacheDomain {
        self.domain
    }

    #[must_use]
    #[inline]
    pub const fn cache(&self) -> CacheConfig {
        self.cache
    }

    #[must_use]
    #[inline]
    pub const fn block_budget(&self) -> BlockBudget {
        self.block_budget
    }

    #[must_use]
    #[inline]
    pub const fn large_executable_entry_budget(&self) -> bool {
        self.large_executable_entry_budget
    }

    #[must_use]
    #[inline]
    pub const fn max_cached_units(&self) -> Option<usize> {
        self.max_cached_units
    }

    #[must_use]
    #[inline]
    pub const fn block_linking(&self) -> bool {
        self.block_link_enabled
    }

    #[must_use]
    #[inline]
    pub const fn smc_platform(&self) -> Option<SmcPlatform> {
        self.smc_platform
    }
}
