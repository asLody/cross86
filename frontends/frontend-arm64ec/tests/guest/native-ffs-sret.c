#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <windows.h>

// Keep this layout identical to native-ffs-sret-dll.c. The alignment makes
// the native ABI return this object through a hidden result pointer.
typedef struct __attribute__((aligned(32))) {
    uint64_t lo;
    uint64_t hi;
} NativeFfsSret;

extern uintptr_t native_ffs_sret_call(void *target, NativeFfsSret *out, uint64_t seed);

int main(void) {
    static const unsigned char ffs[] = {
        0x48, 0x8b, 0xc4, 0x48, 0x89, 0x58, 0x20, 0x55, 0x5d, 0xe9,
    };
    HMODULE module = LoadLibraryW(L"native-ffs-sret-dll.dll");
    if (module == NULL) {
        fprintf(stderr, "LoadLibrary failed: %lu\n", GetLastError());
        return 2;
    }
    void *target = (void *)GetProcAddress(module, "native_ffs_sret");
    if (target == NULL) {
        fprintf(stderr, "GetProcAddress failed: %lu\n", GetLastError());
        return 3;
    }
    if (memcmp(target, ffs, sizeof(ffs)) != 0) {
        fprintf(stderr, "native_ffs_sret is not an x64 FFS export\n");
        return 4;
    }

    // The assembly wrapper has one indirect CALL instruction. Reuse it for
    // the first resolution and later cache hits, with distinguishable values.
    unsigned int failures = 0;
    for (unsigned int iteration = 0; iteration < 4; ++iteration) {
        NativeFfsSret out = {0};
        uint64_t seed = UINT64_C(0x123456789abcdef0) + iteration;
        uint64_t expected_lo = (seed ^ UINT64_C(0x9e3779b97f4a7c15)) + 7;
        uint64_t expected_hi = expected_lo ^ UINT64_C(0xd1b54a32d192ed03);
        uintptr_t result = native_ffs_sret_call(target, &out, seed);
        int contents_ok = out.lo == expected_lo && out.hi == expected_hi;
        int rax_ok = result == (uintptr_t)&out;
        if (!contents_ok || !rax_ok) {
            fprintf(stderr,
                    "iteration %u: lo=%016" PRIx64 " hi=%016" PRIx64
                    " expected=%016" PRIx64 ",%016" PRIx64
                    " RAX=%016" PRIxPTR " buffer=%016" PRIxPTR "\n",
                    iteration, out.lo, out.hi, expected_lo, expected_hi,
                    result, (uintptr_t)&out);
            // Still run the later calls if the first one fails, so failure
            // diagnostics also cover the warm native-transfer cache.
            failures |= (!contents_ok ? 1 : 0) | (!rax_ok ? 2 : 0);
        }
    }
    FreeLibrary(module);
    // Distinguish content corruption, RAX corruption, and both.
    return failures == 0 ? 94 : 10 + failures;
}
