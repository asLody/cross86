#include <stdint.h>

// An x64 build (BENCH_NATIVE_X64_BASELINE) measures the same calls without a
// translator boundary, for example under Rosetta.
#if !defined(_M_ARM64EC) && !defined(__arm64ec__) && !defined(BENCH_NATIVE_X64_BASELINE)
#error translator-bench-native must be built as ARM64EC
#endif

#if defined(__clang__) || defined(__GNUC__)
#define NOINLINE __attribute__((noinline))
#else
#define NOINLINE __declspec(noinline)
#endif

#define EXPORT __declspec(dllexport)

typedef uint64_t (*x64_callback_fn)(uint64_t value);

EXPORT NOINLINE uint64_t cross86_bench_native_leaf(uint64_t value) {
    return value * 0x9e3779b97f4a7c15ULL + 0xd1b54a32d192ed03ULL;
}

EXPORT NOINLINE uint64_t cross86_bench_native_leaf_alt(uint64_t value) {
    return (value ^ 0xa0761d6478bd642fULL) * 0xe7037ed1a0b428dbULL;
}

static NOINLINE uint64_t native_mix(uint64_t value) {
    return (value >> 29) ^ (value << 7);
}

// Not a pure integer leaf (it calls another function and keeps a frame), so a
// translator cannot call it without the full native exit.
EXPORT NOINLINE uint64_t cross86_bench_native_exit(uint64_t value) {
    return native_mix(value * 0xbf58476d1ce4e5b9ULL) + 0x94d049bb133111ebULL;
}

EXPORT NOINLINE uint64_t cross86_bench_native_args(
    uint64_t a0,
    uint64_t a1,
    uint64_t a2,
    uint64_t a3,
    uint64_t a4,
    uint64_t a5,
    uint64_t a6,
    uint64_t a7
) {
    return (a0 ^ a4) + (a1 ^ a5) + (a2 ^ a6) + (a3 ^ a7);
}

EXPORT NOINLINE uint64_t cross86_bench_native_roundtrip(
    x64_callback_fn callback,
    uint64_t value
) {
    return callback(value) + 0x94d049bb133111ebULL;
}

EXPORT NOINLINE uint64_t cross86_bench_native_callback_loop(
    x64_callback_fn callback,
    uint64_t value,
    uint64_t iterations
) {
    for (uint64_t i = 0; i < iterations; ++i) {
        value = callback(value ^ i);
    }
    return value;
}
