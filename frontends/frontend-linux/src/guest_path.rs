use alloc::ffi::CString;
use alloc::vec;
use alloc::vec::Vec;

use runtime::frontend::GuestMode;

use crate::{abi, hostcalls};

pub(crate) fn resolve_guest_linux_path_bytes(guest_mode: GuestMode, path: &[u8]) -> Vec<u8> {
    resolve_guest_linux_path_bytes_with_prefix(guest_mode, None, path)
}

pub(crate) fn resolve_guest_linux_path_bytes_with_prefix(
    guest_mode: GuestMode,
    guest_root_prefix: Option<&[u8]>,
    path: &[u8],
) -> Vec<u8> {
    if !path.starts_with(b"/") {
        return path.to_vec();
    }

    guest_linux_resolve_candidates(guest_mode, guest_root_prefix, path)
        .into_iter()
        .find(|candidate| host_path_exists(candidate))
        .unwrap_or_else(|| path.to_vec())
}

pub(crate) fn guest_linux_resolve_candidates(
    guest_mode: GuestMode,
    guest_root_prefix: Option<&[u8]>,
    path: &[u8],
) -> Vec<Vec<u8>> {
    let guest_candidates = guest_linux_rewrite_candidates(guest_mode, path);
    let mut candidates = Vec::new();

    if let Some(root_prefix) = guest_root_prefix {
        for candidate in &guest_candidates {
            push_root_prefixed_candidate(&mut candidates, root_prefix, candidate);
        }
    }

    for candidate in guest_candidates {
        push_unique_candidate(&mut candidates, candidate);
    }

    candidates
}

pub(crate) fn guest_linux_rewrite_candidates(guest_mode: GuestMode, path: &[u8]) -> Vec<Vec<u8>> {
    let mut candidates = vec![path.to_vec()];

    if guest_mode != GuestMode::X86_64 {
        return candidates;
    }

    push_prefixed_candidate(
        &mut candidates,
        path,
        b"/lib/x86_64-linux-gnu/",
        b"/usr/x86_64-linux-gnu/lib/",
    );
    push_prefixed_candidate(
        &mut candidates,
        path,
        b"/usr/lib/x86_64-linux-gnu/",
        b"/usr/x86_64-linux-gnu/lib/",
    );
    push_prefixed_candidate(
        &mut candidates,
        path,
        b"/lib64/",
        b"/usr/x86_64-linux-gnu/lib64/",
    );
    push_prefixed_candidate(
        &mut candidates,
        path,
        b"/lib64/",
        b"/usr/x86_64-linux-gnu/lib/",
    );

    candidates
}

pub(crate) fn infer_guest_root_prefix_from_host_path(path: &[u8]) -> Option<Vec<u8>> {
    if !path.starts_with(b"/") {
        return None;
    }

    find_linux_rootfs_ancestor(path).map(<[u8]>::to_vec)
}

pub(crate) fn guest_root_prefix_from_path(path: &[u8]) -> Option<Vec<u8>> {
    if !path.starts_with(b"/") {
        return None;
    }

    let root = &path[..trim_trailing_slashes(path)];
    looks_like_linux_rootfs(root).then(|| root.to_vec())
}

fn find_linux_rootfs_ancestor(path: &[u8]) -> Option<&[u8]> {
    let mut end = path.len();
    while let Some(parent_end) = parent_path_end(&path[..end]) {
        if parent_end == 0 {
            break;
        }
        let candidate = &path[..parent_end];
        if looks_like_linux_rootfs(candidate) {
            return Some(candidate);
        }
        end = parent_end;
    }
    None
}

fn parent_path_end(path: &[u8]) -> Option<usize> {
    let trimmed = trim_trailing_slashes(path);
    if trimmed <= 1 {
        return None;
    }
    path[..trimmed].iter().rposition(|byte| *byte == b'/')
}

fn trim_trailing_slashes(path: &[u8]) -> usize {
    let mut end = path.len();
    while end > 1 && path[end - 1] == b'/' {
        end -= 1;
    }
    end
}

fn looks_like_linux_rootfs(path: &[u8]) -> bool {
    has_child(path, b"etc") && has_child(path, b"usr") && has_any_child(path, LINUX_ROOT_MARKERS)
}

const LINUX_ROOT_MARKERS: &[&[u8]] = &[b"bin", b"sbin", b"lib", b"lib64", b"usr/bin"];

fn has_any_child(path: &[u8], names: &[&[u8]]) -> bool {
    names.iter().any(|name| has_child(path, name))
}

fn has_child(path: &[u8], name: &[u8]) -> bool {
    let mut child = Vec::with_capacity(path.len() + 1 + name.len());
    child.extend_from_slice(path);
    if !path.ends_with(b"/") {
        child.push(b'/');
    }
    child.extend_from_slice(name);
    host_path_exists(&child)
}

fn push_prefixed_candidate(
    candidates: &mut Vec<Vec<u8>>,
    path: &[u8],
    from_prefix: &[u8],
    to_prefix: &[u8],
) {
    let Some(suffix) = path.strip_prefix(from_prefix) else {
        return;
    };
    let mut candidate = Vec::with_capacity(to_prefix.len() + suffix.len());
    candidate.extend_from_slice(to_prefix);
    candidate.extend_from_slice(suffix);
    push_unique_candidate(candidates, candidate);
}

fn push_root_prefixed_candidate(candidates: &mut Vec<Vec<u8>>, root_prefix: &[u8], path: &[u8]) {
    if !path.starts_with(b"/") {
        return;
    }
    let mut candidate = Vec::with_capacity(root_prefix.len() + path.len());
    candidate.extend_from_slice(root_prefix);
    candidate.extend_from_slice(path);
    push_unique_candidate(candidates, candidate);
}

fn push_unique_candidate(candidates: &mut Vec<Vec<u8>>, candidate: Vec<u8>) {
    if !candidates.iter().any(|existing| existing == &candidate) {
        candidates.push(candidate);
    }
}

fn host_path_exists(path: &[u8]) -> bool {
    let Ok(c_path) = CString::new(path) else {
        return false;
    };
    hostcalls::fstatat(abi::AT_FDCWD, &c_path, 0).is_ok()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::string::String;

    #[test]
    fn x86_64_guest_library_paths_map_to_multiarch_sysroot() {
        assert_eq!(
            guest_linux_rewrite_candidates(GuestMode::X86_64, b"/lib64/ld-linux-x86-64.so.2"),
            vec![
                b"/lib64/ld-linux-x86-64.so.2".to_vec(),
                b"/usr/x86_64-linux-gnu/lib64/ld-linux-x86-64.so.2".to_vec(),
                b"/usr/x86_64-linux-gnu/lib/ld-linux-x86-64.so.2".to_vec(),
            ]
        );
        assert_eq!(
            guest_linux_rewrite_candidates(GuestMode::X86_64, b"/lib/x86_64-linux-gnu/libc.so.6"),
            vec![
                b"/lib/x86_64-linux-gnu/libc.so.6".to_vec(),
                b"/usr/x86_64-linux-gnu/lib/libc.so.6".to_vec(),
            ]
        );
        assert_eq!(
            guest_linux_rewrite_candidates(
                GuestMode::X86_64,
                b"/usr/lib/x86_64-linux-gnu/libm.so.6",
            ),
            vec![
                b"/usr/lib/x86_64-linux-gnu/libm.so.6".to_vec(),
                b"/usr/x86_64-linux-gnu/lib/libm.so.6".to_vec(),
            ]
        );
    }

    #[test]
    fn infers_guest_root_prefix_from_rootfs_program_path() {
        let root = TestRootfs::new("program");

        let program = root.child(b"usr/bin/python3.13");
        assert_eq!(
            infer_guest_root_prefix_from_host_path(&program),
            Some(root.bytes())
        );
        assert_eq!(infer_guest_root_prefix_from_host_path(b"python3.13"), None);
    }

    #[test]
    fn does_not_infer_root_prefix_from_unproven_markers() {
        assert_eq!(
            infer_guest_root_prefix_from_host_path(b"/cross86-root/usr/bin/python3.13"),
            None
        );
    }

    #[test]
    fn accepts_explicit_linux_root_prefix() {
        let root = TestRootfs::new("explicit");
        let mut with_slash = root.bytes();
        with_slash.push(b'/');

        assert_eq!(guest_root_prefix_from_path(&with_slash), Some(root.bytes()));
        assert_eq!(guest_root_prefix_from_path(b"relative-root"), None);
    }

    #[test]
    fn real_rootfs_ancestor_wins_over_application_bin_directory() {
        let root = TestRootfs::new("apphost");

        let program = root.child(b"tmp/app/bin/Debug/net8.0/hello");
        assert_eq!(
            infer_guest_root_prefix_from_host_path(&program),
            Some(root.bytes())
        );
    }

    #[test]
    fn root_prefix_resolves_dotnet_install_location() {
        let root = TestRootfs::new("dotnet");
        root.create_file(b"etc/dotnet/install_location_x64");

        assert_eq!(
            resolve_guest_linux_path_bytes_with_prefix(
                GuestMode::X86_64,
                Some(&root.bytes()),
                b"/etc/dotnet/install_location_x64",
            ),
            root.child(b"etc/dotnet/install_location_x64")
        );
    }

    struct TestRootfs {
        path: Vec<u8>,
    }

    impl TestRootfs {
        fn new(name: &str) -> Self {
            let path =
                std::format!("/tmp/cross86-rootfs-test-{}-{name}", std::process::id()).into_bytes();
            let root = Self { path };
            let root_string = String::from_utf8(root.path.clone()).unwrap();
            let _ = fs::remove_dir_all(&root_string);
            fs::create_dir_all(std::format!("{root_string}/etc")).unwrap();
            fs::create_dir_all(std::format!("{root_string}/usr/bin")).unwrap();
            root
        }

        fn child(&self, suffix: &[u8]) -> Vec<u8> {
            let mut path = Vec::with_capacity(self.path.len() + 1 + suffix.len());
            path.extend_from_slice(&self.path);
            path.push(b'/');
            path.extend_from_slice(suffix);
            path
        }

        fn bytes(&self) -> Vec<u8> {
            self.path.clone()
        }

        fn create_file(&self, suffix: &[u8]) {
            let path = self.child(suffix);
            let path_string = String::from_utf8(path).unwrap();
            if let Some(parent) = std::path::Path::new(&path_string).parent() {
                fs::create_dir_all(parent).unwrap();
            }
            fs::write(path_string, b"").unwrap();
        }
    }

    impl Drop for TestRootfs {
        fn drop(&mut self) {
            let root = String::from_utf8_lossy(&self.path);
            let _ = fs::remove_dir_all(root.as_ref());
        }
    }

    #[test]
    fn guest_root_prefix_is_applied_before_multiarch_fallbacks() {
        let root_prefix = b"/Users/me/OrbStack/ubuntu-x86";
        assert_eq!(
            guest_linux_resolve_candidates(
                GuestMode::X86_64,
                Some(root_prefix),
                b"/lib64/ld-linux-x86-64.so.2",
            ),
            vec![
                b"/Users/me/OrbStack/ubuntu-x86/lib64/ld-linux-x86-64.so.2".to_vec(),
                b"/Users/me/OrbStack/ubuntu-x86/usr/x86_64-linux-gnu/lib64/ld-linux-x86-64.so.2"
                    .to_vec(),
                b"/Users/me/OrbStack/ubuntu-x86/usr/x86_64-linux-gnu/lib/ld-linux-x86-64.so.2"
                    .to_vec(),
                b"/lib64/ld-linux-x86-64.so.2".to_vec(),
                b"/usr/x86_64-linux-gnu/lib64/ld-linux-x86-64.so.2".to_vec(),
                b"/usr/x86_64-linux-gnu/lib/ld-linux-x86-64.so.2".to_vec(),
            ]
        );
    }
}
