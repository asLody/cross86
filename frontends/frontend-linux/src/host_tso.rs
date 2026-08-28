use backend_aarch64::TranslationOptions;
use runtime::frontend::GuestMode;

use crate::{host_abi, hostcalls};

pub(crate) fn configure_for_guest(guest_mode: GuestMode, options: &mut TranslationOptions) -> bool {
    if !matches!(guest_mode, GuestMode::X86_64 | GuestMode::X86) {
        return false;
    }

    let Ok(host_mode) = hostcalls::prctl(host_abi::PR_GET_MEM_MODEL, 0, 0, 0, 0) else {
        *options = options.with_hardware_tso_enabled(false);
        return false;
    };

    // The configured mode is a software fallback. Hardware TSO supersedes it
    // only when this option is enabled and process negotiation succeeds.
    if !options.use_hardware_tso {
        if host_mode == host_abi::PR_SET_MEM_MODEL_TSO {
            let _ = hostcalls::prctl(
                host_abi::PR_SET_MEM_MODEL,
                host_abi::PR_SET_MEM_MODEL_DEFAULT as usize,
                0,
                0,
                0,
            );
        }
        return false;
    }

    if host_mode == host_abi::PR_SET_MEM_MODEL_TSO {
        *options = options.with_hardware_tso_enabled(true);
        return true;
    }
    if host_mode != host_abi::PR_SET_MEM_MODEL_DEFAULT {
        *options = options.with_hardware_tso_enabled(false);
        return false;
    }
    let enabled = hostcalls::prctl(
        host_abi::PR_SET_MEM_MODEL,
        host_abi::PR_SET_MEM_MODEL_TSO as usize,
        0,
        0,
        0,
    )
    .is_ok();
    *options = options.with_hardware_tso_enabled(enabled);
    enabled
}
