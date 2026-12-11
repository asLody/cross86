#include <stdint.h>
#include <string.h>
#include <windows.h>

extern void xstate_only_run(uint8_t *observed);
extern char xstate_only_fault;
extern char xstate_only_resume;
extern void *WINAPI RtlLocateExtendedFeature(void *context_ex, ULONG feature,
                                             ULONG *length);

static const uint8_t expected[16] = {
    0xf0, 0xe1, 0xd2, 0xc3, 0xb4, 0xa5, 0x96, 0x87,
    0x78, 0x69, 0x5a, 0x4b, 0x3c, 0x2d, 0x1e, 0x0f,
};

static LONG CALLBACK rewrite_xstate(EXCEPTION_POINTERS *exception) {
    CONTEXT *context = exception->ContextRecord;
    if (exception->ExceptionRecord->ExceptionCode != EXCEPTION_ACCESS_VIOLATION ||
        context->Rip != (DWORD64)&xstate_only_fault) {
        return EXCEPTION_CONTINUE_SEARCH;
    }
    uint8_t *ymm = RtlLocateExtendedFeature(context + 1, 2, NULL);
    if (!ymm) {
        return EXCEPTION_CONTINUE_SEARCH;
    }
    memcpy(ymm + 6 * 16, expected, sizeof(expected));
    context->ContextFlags = CONTEXT_CONTROL | CONTEXT_XSTATE;
    context->Rip = (DWORD64)&xstate_only_resume;
    return EXCEPTION_CONTINUE_EXECUTION;
}

int main(void) {
    uint8_t observed[32] = {0};
    if (!AddVectoredExceptionHandler(1, rewrite_xstate)) {
        return 2;
    }
    xstate_only_run(observed);
    return memcmp(observed + 16, expected, sizeof(expected)) == 0 ? 92 : 10;
}
