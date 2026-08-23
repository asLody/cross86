//! Host requirements for JIT execution.

/// Whether this host can run translated guest code through the crosscheck runner.
///
/// Generation, filtering, and coverage audits work anywhere. Execution needs
/// Linux or Android on AArch64 because recoverable guest faults use that
/// signal model. macOS is not supported and must be refused instead of
/// crashing the host process.
#[must_use]
pub fn supports_execution() -> bool {
    cfg!(all(
        target_arch = "aarch64",
        any(target_os = "linux", target_os = "android")
    ))
}

/// Error text for an unsupported execution host.
#[must_use]
pub fn unsupported_execution_message() -> &'static str {
    if cfg!(any(target_os = "macos", target_os = "ios")) {
        "crosscheck execution is not supported on macOS; run it on Linux (for example via Orb)"
    } else if !cfg!(target_arch = "aarch64") {
        "crosscheck execution requires an AArch64 host"
    } else {
        "crosscheck execution is not supported on this host"
    }
}

/// Exit with a clear error when this host cannot execute translated cases.
pub fn refuse_unsupported_host() {
    if supports_execution() {
        return;
    }
    eprintln!("error: {}", unsupported_execution_message());
    std::process::exit(2);
}

#[cfg(test)]
mod tests {
    use super::{supports_execution, unsupported_execution_message};
    use crate::cross86_runner::Cross86Runner;
    use runtime::frontend::GuestMode;

    #[test]
    fn execution_support_matches_linux_android_aarch64() {
        assert_eq!(
            supports_execution(),
            cfg!(all(
                target_arch = "aarch64",
                any(target_os = "linux", target_os = "android")
            ))
        );
    }

    #[cfg(any(target_os = "macos", target_os = "ios"))]
    #[test]
    fn macos_runner_refuses_execution() {
        match Cross86Runner::new(GuestMode::X86_64) {
            Ok(_) => panic!("macOS must refuse execution"),
            Err(error) => assert!(
                error.to_string().contains(unsupported_execution_message()),
                "{error}"
            ),
        }
    }
}
