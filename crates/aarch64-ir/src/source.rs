/// Guest instruction represented by an IR source position.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
#[repr(transparent)]
pub struct GuestSource {
    ip: u64,
}

impl GuestSource {
    #[must_use]
    pub const fn new(ip: u64) -> Self {
        Self { ip }
    }

    #[must_use]
    pub const fn ip(&self) -> u64 {
        self.ip
    }
}

const _: () = assert!(core::mem::size_of::<GuestSource>() == 8);
