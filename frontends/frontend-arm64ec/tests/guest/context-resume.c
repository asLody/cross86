#include <stdint.h>
#include <string.h>
#include <windows.h>

typedef struct {
    uint64_t rbx;
    uint64_t r12;
    uint64_t r15;
    uint64_t rflags;
    _Alignas(32) uint8_t ymm6[32];
    uint8_t ymm15[32];
} Observed;

extern void context_resume_probe(Observed *observed);
extern char context_resume_fault;
extern char context_resume_target;
extern void *WINAPI RtlLocateExtendedFeature(void *context_ex, ULONG feature,
                                             ULONG *length);

static const uint64_t rbx_value = 0x1122334455667788;
static const uint64_t r12_value = 0x2132435465768798;
static const uint64_t r15_value = 0x31425364758697a8;
static const uint32_t arithmetic_flags =
    (1u << 0) | (1u << 4) | (1u << 7) | (1u << 11);
static const uint32_t resumed_flags =
    (1u << 0) | (1u << 2) | (1u << 7) | (1u << 11);

static const uint8_t xmm6_value[16] = {
    0x03, 0x14, 0x25, 0x36, 0x47, 0x58, 0x69, 0x7a,
    0x8b, 0x9c, 0xad, 0xbe, 0xcf, 0xd0, 0xe1, 0xf2,
};
static const uint8_t ymm6_high[16] = {
    0xf1, 0xe2, 0xd3, 0xc4, 0xb5, 0xa6, 0x97, 0x88,
    0x79, 0x6a, 0x5b, 0x4c, 0x3d, 0x2e, 0x1f, 0x00,
};
static const uint8_t xmm15_value[16] = {
    0x10, 0x32, 0x54, 0x76, 0x98, 0xba, 0xdc, 0xfe,
    0xef, 0xcd, 0xab, 0x89, 0x67, 0x45, 0x23, 0x01,
};
static const uint8_t ymm15_high[16] = {
    0x55, 0xaa, 0x66, 0x99, 0x77, 0x88, 0x44, 0xbb,
    0x33, 0xcc, 0x22, 0xdd, 0x11, 0xee, 0x00, 0xff,
};

static LONG CALLBACK rewrite_context(EXCEPTION_POINTERS *exception) {
    CONTEXT *context = exception->ContextRecord;
    if (exception->ExceptionRecord->ExceptionCode != EXCEPTION_ACCESS_VIOLATION ||
        context->Rip != (DWORD64)&context_resume_fault) {
        return EXCEPTION_CONTINUE_SEARCH;
    }

    context->Rbx = rbx_value;
    context->R12 = r12_value;
    context->R15 = r15_value;
    context->EFlags =
        (context->EFlags & ~0x8d5u) | arithmetic_flags | 0x2;
    memcpy(&context->Xmm6, xmm6_value, sizeof(xmm6_value));
    memcpy(&context->Xmm15, xmm15_value, sizeof(xmm15_value));

    uint8_t *ymm = RtlLocateExtendedFeature(context + 1, 2, NULL);
    if (!ymm) {
        return EXCEPTION_CONTINUE_SEARCH;
    }
    memcpy(ymm + 6 * 16, ymm6_high, sizeof(ymm6_high));
    memcpy(ymm + 15 * 16, ymm15_high, sizeof(ymm15_high));
    context->Rip = (DWORD64)&context_resume_target;
    return EXCEPTION_CONTINUE_EXECUTION;
}

int main(void) {
    Observed observed = {0};
    PVOID handler = AddVectoredExceptionHandler(1, rewrite_context);
    if (!handler) {
        return 2;
    }
    context_resume_probe(&observed);
    RemoveVectoredExceptionHandler(handler);

    if (observed.rbx != rbx_value || observed.r12 != r12_value ||
        observed.r15 != r15_value) {
        return 3;
    }
    if ((observed.rflags & 0x8d5u) != resumed_flags) {
        return 4;
    }
    if (memcmp(observed.ymm6, xmm6_value, 16) ||
        memcmp(observed.ymm15, xmm15_value, 16)) {
        return 5;
    }
    if (memcmp(observed.ymm6 + 16, ymm6_high, 16) ||
        memcmp(observed.ymm15 + 16, ymm15_high, 16)) {
        return 6;
    }
    return 78;
}
