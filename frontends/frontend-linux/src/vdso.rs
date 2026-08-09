use alloc::sync::Arc;
use alloc::vec::Vec;

const PAGE_SIZE: usize = 0x1000;
const X86_64_VDSO_BLOB: &[u8] = include_bytes!("vdso/x86_64-linux-vdso.so.1");

pub(crate) fn build_x86_64_vdso_blob() -> Result<Arc<[u8]>, i32> {
    debug_assert!(X86_64_VDSO_BLOB.len() <= PAGE_SIZE);
    let blob = Vec::from(X86_64_VDSO_BLOB);
    Ok(Arc::<[u8]>::from(blob))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bundled_vdso_exports_expected_symbols() {
        let blob = build_x86_64_vdso_blob().unwrap();
        assert_eq!(&blob[0..4], b"\x7FELF");
        assert!(blob.len() <= PAGE_SIZE);
        for needle in [
            b"linux-vdso.so.1".as_slice(),
            b"LINUX_2.6".as_slice(),
            b"__vdso_time\0".as_slice(),
            b"time\0".as_slice(),
            b"__vdso_gettimeofday\0".as_slice(),
            b"gettimeofday\0".as_slice(),
            b"__vdso_clock_gettime\0".as_slice(),
            b"clock_gettime\0".as_slice(),
            b"__vdso_clock_getres\0".as_slice(),
            b"clock_getres\0".as_slice(),
            b"__vdso_getcpu\0".as_slice(),
            b"getcpu\0".as_slice(),
            b"__vdso_getrandom\0".as_slice(),
            b"getrandom\0".as_slice(),
        ] {
            assert!(
                blob.windows(needle.len()).any(|window| window == needle),
                "missing bytes {:?}",
                needle
            );
        }
    }
}
