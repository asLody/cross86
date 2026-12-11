use runtime::context::GuestContext;
use runtime::execution::ExitRecord;
use runtime::frontend::GuestMode;

use crate::ntdll;

pub fn execute(context: &mut GuestContext, exit: ExitRecord) -> bool {
    windows_aarch64::xstate::execute(
        context,
        exit,
        GuestMode::X86_64,
        ntdll::read_memory,
        ntdll::write_memory,
    )
}
