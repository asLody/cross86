#include <stdio.h>
#include <windows.h>

extern void ymm_seh_probe(unsigned char *result);
extern char ymm_fault;
extern char ymm_resume;
extern void *WINAPI RtlLocateExtendedFeature(void *context_ex, ULONG feature, ULONG *length);

static ULONG observed_context_flags;
static int observed_ymm_available;
static unsigned char observed_ymm_high;

static LONG CALLBACK resume_after_fault(EXCEPTION_POINTERS *exception) {
    if (exception->ExceptionRecord->ExceptionCode != EXCEPTION_ACCESS_VIOLATION ||
        exception->ContextRecord->Rip != (DWORD64)&ymm_fault) {
        return EXCEPTION_CONTINUE_SEARCH;
    }
    observed_context_flags = exception->ContextRecord->ContextFlags;
    unsigned char *ymm = RtlLocateExtendedFeature(
        exception->ContextRecord + 1, 2, NULL);
    if (ymm) {
        observed_ymm_available = 1;
        observed_ymm_high = ymm[6 * 16];
    }
    exception->ContextRecord->Rip = (DWORD64)&ymm_resume;
    return EXCEPTION_CONTINUE_EXECUTION;
}

int main(void) {
    static const unsigned char expected[32] = {
        0x03, 0x14, 0x25, 0x36, 0x47, 0x58, 0x69, 0x7a,
        0x8b, 0x9c, 0xad, 0xbe, 0xcf, 0xd0, 0xe1, 0xf2,
        0xf1, 0xe2, 0xd3, 0xc4, 0xb5, 0xa6, 0x97, 0x88,
        0x79, 0x6a, 0x5b, 0x4c, 0x3d, 0x2e, 0x1f, 0x00,
    };
    _Alignas(32) unsigned char result[64] = {0};
    PVOID handler = AddVectoredExceptionHandler(1, resume_after_fault);
    if (!handler) {
        return 2;
    }

    ymm_seh_probe(result);
    RemoveVectoredExceptionHandler(handler);
    for (unsigned int index = 0; index < 48; ++index) {
        const unsigned int lane = index % sizeof(expected);
        if (result[index] != expected[lane]) {
            fprintf(stderr,
                    "ymm mismatch at %u: got=%02x expected=%02x flags=%08lx "
                    "xstate=%d captured=%02x\n",
                    index, result[index], expected[lane],
                    observed_context_flags, observed_ymm_available,
                    observed_ymm_high);
            return 3;
        }
    }
    if (!(observed_context_flags & CONTEXT_XSTATE) ||
        !observed_ymm_available || observed_ymm_high != expected[16]) {
        return 4;
    }
    return 53;
}
