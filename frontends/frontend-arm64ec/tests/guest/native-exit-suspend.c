#include <windows.h>
#include <intrin.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

typedef uint64_t (*native_fn)(uint64_t);
extern uint64_t native_exit_with_doorbell(native_fn, volatile LONG *, uint64_t, unsigned);

static LONG WINAPI fault(EXCEPTION_POINTERS *p) {
    fprintf(stderr, "unexpected exception %08lx pc=%p rsp=%llx\n",
            p->ExceptionRecord->ExceptionCode, p->ExceptionRecord->ExceptionAddress,
            (unsigned long long)p->ContextRecord->Rsp);
    fflush(stderr);
    ExitProcess(91);
    return EXCEPTION_CONTINUE_SEARCH;
}

int main(void) {
    static const unsigned char ffs[] = {
        0x48, 0x8b, 0xc4, 0x48, 0x89, 0x58, 0x20, 0x55, 0x5d, 0xe9,
    };
    HMODULE dll = LoadLibraryA("native-exit-suspend-dll.dll");
    native_fn target;
    unsigned char *area;
    volatile LONG *doorbell;
    if (!dll) return 2;
    target = (native_fn)GetProcAddress(dll, "native_exit_token");
    if (!target) return 3;
    if (memcmp((const void *)target, ffs, sizeof(ffs))) return 4;

    // ARM64EC CPU area and its suspension doorbell, matching entry.S.
    area = (unsigned char *)(uintptr_t)__readgsqword(0x1788);
    if (!area) return 5;
    doorbell = *(volatile LONG **)(area + 0x20);
    if (!doorbell) return 6;
    SetErrorMode(SEM_NOGPFAULTERRORBOX);
    AddVectoredExceptionHandler(1, fault);

    // Warm the same non-leaf FFS call site, then request suspension immediately
    // before each CALL. One assembly block makes the native-exit trap reliable
    // without depending on another thread's timing.
    for (unsigned phase = 0; phase < 2; ++phase) {
        for (unsigned i = 0; i < 128; ++i) {
            uint64_t seed = UINT64_C(0x123456789abcdef0) + i;
            uint64_t expected = (seed ^ UINT64_C(0x9e3779b97f4a7c15)) + 8;
            uint64_t actual = native_exit_with_doorbell(target, doorbell, seed, phase);
            if (actual != expected) {
                fprintf(stderr, "wrong result phase=%u iteration=%u actual=%llx expected=%llx\n",
                        phase, i, (unsigned long long)actual, (unsigned long long)expected);
                return 7;
            }
            if (*doorbell) return 8;
        }
        printf("native-exit-suspend phase %u passed\n", phase);
        fflush(stdout);
    }
    return 95;
}
