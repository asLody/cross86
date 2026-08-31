use aarch64_ir::MemoryOrder;
use alloc::collections::VecDeque;
use hashbrown::HashMap;
use runtime::compile::{CodeImage, CodeImageId, CompileRequest, TranslationContext};
use runtime::frontend::GuestMode;

use super::output::{Aarch64CompileOutput, Aarch64CompileTemplate};

pub(super) const MAX_CODE_BYTES: usize = 32;
pub(super) const MAX_INSTRUCTIONS: usize = 8;
const CAPACITY: usize = 128;

#[derive(Copy, Clone, Debug, Eq, Hash, PartialEq)]
pub(super) struct TailCompileKey {
    code: [u8; MAX_CODE_BYTES],
    memory_orders: [MemoryOrder; MAX_INSTRUCTIONS],
    code_len: u8,
    memory_order_len: u8,
    guest_mode: GuestMode,
    context: TranslationContext,
}

impl TailCompileKey {
    pub(super) fn new(
        request: CompileRequest,
        context: TranslationContext,
        code: &[u8],
        memory_orders: &[MemoryOrder],
    ) -> Option<Self> {
        if code.is_empty() || code.len() > MAX_CODE_BYTES || memory_orders.len() > MAX_INSTRUCTIONS
        {
            return None;
        }
        let mut key = Self {
            code: [0; MAX_CODE_BYTES],
            memory_orders: [MemoryOrder::Relaxed; MAX_INSTRUCTIONS],
            code_len: code.len() as u8,
            memory_order_len: memory_orders.len() as u8,
            guest_mode: request.guest_mode,
            context,
        };
        key.code[..code.len()].copy_from_slice(code);
        key.memory_orders[..memory_orders.len()].copy_from_slice(memory_orders);
        Some(key)
    }

    pub(super) fn image(self, guest_rip: u64) -> Option<CodeImage> {
        let end = guest_rip.checked_add(u64::from(self.code_len))?;
        CodeImage::new(CodeImageId::new([0; CodeImageId::LEN]), guest_rip, end)
    }
}

#[derive(Debug, Default)]
pub(crate) struct TailCompileCache {
    entries: HashMap<TailCompileKey, Aarch64CompileTemplate>,
    order: VecDeque<TailCompileKey>,
}

impl TailCompileCache {
    pub(super) fn instantiate(
        &self,
        key: TailCompileKey,
        image: CodeImage,
    ) -> Option<Aarch64CompileOutput> {
        self.entries.get(&key)?.instantiate(image).ok()
    }

    pub(super) fn insert(&mut self, key: TailCompileKey, template: Aarch64CompileTemplate) {
        if let Some(entry) = self.entries.get_mut(&key) {
            *entry = template;
            return;
        }
        if self.entries.len() == CAPACITY
            && let Some(oldest) = self.order.pop_front()
        {
            self.entries.remove(&oldest);
        }
        self.entries.insert(key, template);
        self.order.push_back(key);
    }
}
