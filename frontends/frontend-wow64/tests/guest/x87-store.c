#include <windows.h>
#include <stdint.h>
#include <stdio.h>

struct store_case {
    uint64_t bits;
    uint32_t expected[4];
    unsigned directions;
    unsigned exceptions;
};

static const struct store_case cases[] = {
    {0x3ff0000000000000, {0x3f800000, 0x3f800000, 0x3f800000, 0x3f800000}, 0, 0},
    {0x8000000000000000, {0x80000000, 0x80000000, 0x80000000, 0x80000000}, 0, 0},
    {0x3ff0000010000000, {0x3f800000, 0x3f800000, 0x3f800001, 0x3f800000}, 4, 0x20},
    {0xbff0000010000000, {0xbf800000, 0xbf800001, 0xbf800000, 0xbf800000}, 2, 0x20},
    {0x3ff0000030000000, {0x3f800002, 0x3f800001, 0x3f800002, 0x3f800001}, 5, 0x20},
    {0x3690000000000000, {0, 0, 1, 0}, 4, 0x30},
    {0xb690000000000000, {0x80000000, 0x80000001, 0x80000000, 0x80000000}, 2, 0x30},
    {0x47f0000000000000, {0x7f800000, 0x7f7fffff, 0x7f800000, 0x7f7fffff}, 5, 0x28},
    {0x7ff0000000000000, {0x7f800000, 0x7f800000, 0x7f800000, 0x7f800000}, 0, 0},
    {0x7ff8000000000000, {0x7fc00000, 0x7fc00000, 0x7fc00000, 0x7fc00000}, 0, 0},
};

static int check_case(const struct store_case *test, unsigned mode, uint32_t mxcsr)
{
    uint16_t control = 0x037f | (mode << 10), before, after, saved_control;
    uint32_t output, popped, flags, saved_mxcsr;
    __asm__ volatile(
        "fninit\n\t"
        "fldcw %[control]\n\t"
        "ldmxcsr %[mxcsr]\n\t"
        "fldl %[input]\n\t"
        "xorl %%eax, %%eax\n\t"
        "stc\n\t"
        "fsts %[output]\n\t"
        "fnstsw %[before]\n\t"
        "fstps %[popped]\n\t"
        "pushfl\n\t"
        "popl %[flags]\n\t"
        "fnstsw %[after]\n\t"
        "fnstcw %[saved_control]\n\t"
        "stmxcsr %[saved_mxcsr]"
        : [output] "=m"(output), [popped] "=m"(popped), [flags] "=r"(flags),
          [before] "=m"(before), [after] "=m"(after),
          [saved_control] "=m"(saved_control), [saved_mxcsr] "=m"(saved_mxcsr)
        : [input] "m"(test->bits), [control] "m"(control), [mxcsr] "m"(mxcsr)
        : "eax", "cc", "st", "memory");
    unsigned status = test->exceptions | (((test->directions >> mode) & 1) << 9);
    if (output != test->expected[mode] || popped != output ||
        (before & 0x3a3f) != (status | 0x3800) || (after & 0x3a3f) != status ||
        (flags & 0x8c5) != 0x45 || saved_control != control || saved_mxcsr != mxcsr) {
        printf("x87 store: bits=%llx mode=%u mxcsr=%x value=%x/%x expected=%x status=%x/%x flags=%x control=%x/%x\n",
               (unsigned long long)test->bits, mode, mxcsr, output, popped,
               test->expected[mode], before, after, flags, saved_control, saved_mxcsr);
        return 0;
    }
    return 1;
}

static int check_random_nearest(const uint32_t *controls, unsigned control_count)
{
    uint64_t seed = UINT64_C(0xaed053abc7986551);
    const uint32_t nearest = 0x1f80;
    for (unsigned i = 0; i < 4096; ++i)
    {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        struct store_case test = {0};
        test.bits = (seed & UINT64_C(0x800fffffffffffff)) |
                    ((UINT64_C(0x381) + i % 253) << 52);
        if (!(i & 7))
            test.bits &= ~UINT64_C(0x1fffffff);
        else if ((i & 7) <= 3)
            test.bits = (test.bits & ~UINT64_C(0x1fffffff)) +
                        UINT64_C(0x10000000) + (int)(i & 7) - 2;
        uint64_t rounded;
        /* SSE2 supplies an independent hardware rounding oracle. */
        __asm__ volatile(
            "ldmxcsr %2; movsd %3, %%xmm0; cvtsd2ss %%xmm0, %%xmm0; "
            "movd %%xmm0, %0; cvtss2sd %%xmm0, %%xmm0; movsd %%xmm0, %1"
            : "=m"(test.expected[0]), "=m"(rounded)
            : "m"(nearest), "m"(test.bits) : "xmm0", "memory");
        test.exceptions = rounded == test.bits ? 0 : 0x20;
        test.directions = (rounded & UINT64_C(0x7fffffffffffffff)) >
                          (test.bits & UINT64_C(0x7fffffffffffffff));
        for (unsigned j = 0; j < control_count; ++j)
            if (!check_case(&test, 0, controls[j])) return 0;
    }
    printf("x87-store: 28672 random/boundary stores match the SSE2 oracle\n");
    return 1;
}

static volatile LONG handled;
static volatile uint32_t *protected_page;

static LONG CALLBACK access_handler(EXCEPTION_POINTERS *pointers)
{
    EXCEPTION_RECORD *record = pointers->ExceptionRecord;
    DWORD old;
    if (record->ExceptionCode != EXCEPTION_ACCESS_VIOLATION ||
        record->NumberParameters < 2 || record->ExceptionInformation[0] != 1 ||
        record->ExceptionInformation[1] != (ULONG_PTR)protected_page)
        return EXCEPTION_CONTINUE_SEARCH;
    if (!VirtualProtect((void *)protected_page, 4096, PAGE_READWRITE, &old))
        return EXCEPTION_CONTINUE_SEARCH;
    InterlockedIncrement(&handled);
    return EXCEPTION_CONTINUE_EXECUTION;
}

int main(void)
{
    const uint32_t controls[] = {0x1f80, 0x9f80, 0x3f80, 0x5f80, 0x7f80, 0x1f95, 0x1fa0};
    for (unsigned i = 0; i < sizeof(cases) / sizeof(cases[0]); ++i)
        for (unsigned mode = 0; mode < 4; ++mode)
            for (unsigned j = 0; j < sizeof(controls) / sizeof(controls[0]); ++j)
                if (!check_case(&cases[i], mode, controls[j])) return 1;

    if (!check_random_nearest(controls, sizeof(controls) / sizeof(controls[0]))) return 6;

    // The extra extended-precision bit changes which side of a binary32 tie
    // the value is on, even when the approximate binary64 stack value ties.
    const unsigned char precise[10] = {1, 0, 0, 0, 0x80, 0, 0, 0x80, 0xff, 0x3f};
    uint32_t output;
    uint16_t status;
    __asm__ volatile("fninit; fldt %2; fstps %0; fnstsw %1"
        : "=m"(output), "=m"(status) : "m"(precise) : "st", "memory");
    if (output != 0x3f800001 || (status & 0x3a3f) != 0x220) return 2;

    protected_page = VirtualAlloc(NULL, 4096, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
    if (!protected_page) return 3;
    PVOID handler = AddVectoredExceptionHandler(1, access_handler);
    DWORD old;
    if (!handler || !VirtualProtect((void *)protected_page, 4096, PAGE_READONLY, &old)) return 4;
    __asm__ volatile("fninit; fld1; fstps %0; fnstsw %1"
        : "=m"(*protected_page), "=m"(status) : : "st", "memory");
    if (handled != 1 || *protected_page != 0x3f800000 || (status & 0x3800)) return 5;
    RemoveVectoredExceptionHandler(handler);
    VirtualFree((void *)protected_page, 0, MEM_RELEASE);

    return 79;
}
