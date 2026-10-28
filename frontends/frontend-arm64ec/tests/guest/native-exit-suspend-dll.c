#include <stdint.h>

static __declspec(noinline) uint64_t mix(uint64_t value) {
    return (value ^ UINT64_C(0x9e3779b97f4a7c15)) + 7;
}

__declspec(dllexport) __declspec(noinline) uint64_t native_exit_token(uint64_t value) {
    return mix(value) + 1;
}
