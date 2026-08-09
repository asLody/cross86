use backend_aarch64::{TranslationOptions, TsoMode};
use runtime::frontend::GuestMode;

use crate::{host_abi, hostcalls};

pub(crate) fn configure_for_guest(
    guest_mode: GuestMode,
    options: &mut TranslationOptions,
    tso_mode_from_env: bool,
) -> bool {
    if !matches!(guest_mode, GuestMode::X86_64 | GuestMode::X86) {
        return false;
    }

    let Ok(host_mode) = hostcalls::prctl(host_abi::PR_GET_MEM_MODEL, 0, 0, 0, 0) else {
        return false;
    };
    if tso_mode_from_env {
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
    if !matches!(options.tso_mode, TsoMode::AcqRel) {
        return false;
    }
    if host_mode == host_abi::PR_SET_MEM_MODEL_TSO {
        options.tso_mode = TsoMode::Relaxed;
        return true;
    }
    if host_mode != host_abi::PR_SET_MEM_MODEL_DEFAULT {
        return false;
    }
    if hostcalls::prctl(
        host_abi::PR_SET_MEM_MODEL,
        host_abi::PR_SET_MEM_MODEL_TSO as usize,
        0,
        0,
        0,
    )
    .is_ok()
    {
        options.tso_mode = TsoMode::Relaxed;
        return true;
    }
    false
}
