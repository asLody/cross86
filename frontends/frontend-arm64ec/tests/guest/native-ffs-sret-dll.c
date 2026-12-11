#include <stdint.h>

#if !defined(_M_ARM64EC) && !defined(__arm64ec__)
#error native-ffs-sret-dll must be built as ARM64EC
#endif

// Keep this layout identical to native-ffs-sret.c.
typedef struct __attribute__((aligned(32))) {
    uint64_t lo;
    uint64_t hi;
} NativeFfsSret;

static __declspec(noinline) uint64_t mix(uint64_t seed) {
    return (seed ^ UINT64_C(0x9e3779b97f4a7c15)) + 7;
}

// The helper call gives the FFS cache a target requiring the full native exit.
__declspec(dllexport) __declspec(noinline)
NativeFfsSret native_ffs_sret(uint64_t seed) {
    NativeFfsSret out;
    out.lo = mix(seed);
    out.hi = out.lo ^ UINT64_C(0xd1b54a32d192ed03);
    return out;
}
