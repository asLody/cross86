#include <windows.h>
#include <stdint.h>
#include <stdio.h>

static int check(uint64_t lhs, uint64_t rhs, uint16_t expected, unsigned quiet,
                 uint32_t mxcsr)
{
    uint16_t status;
    uint32_t flags, saved_mxcsr;
#define COMPARE(instruction) \
    __asm__ volatile( \
        "fninit; ldmxcsr %[mxcsr]; fldl %[rhs]; fldl %[lhs]; " \
        "xorl %%eax, %%eax; stc; " instruction "; " \
        "fnstsw %[status]; pushfl; popl %[flags]; stmxcsr %[saved]" \
        : [status] "=m"(status), [flags] "=r"(flags), [saved] "=m"(saved_mxcsr) \
        : [lhs] "m"(lhs), [rhs] "m"(rhs), [mxcsr] "m"(mxcsr) \
        : "eax", "st", "st(1)", "cc", "memory")
    if (quiet) COMPARE("fucompp");
    else COMPARE("fcompp");
#undef COMPARE
    if ((status & 0x7f3f) != expected || (flags & 0x8c5) != 0x45 || saved_mxcsr != mxcsr) {
        printf("x87 compare: quiet=%u mxcsr=%x status=%x expected=%x flags=%x saved=%x\n",
               quiet, mxcsr, status, expected, flags, saved_mxcsr);
        return 0;
    }
    return 1;
}

int main(void)
{
    const uint32_t controls[] = {0x1f80, 0x1f81, 0x1f82, 0x1fa0, 0x1fbf, 0x3fbf,
                                 0x5fbf, 0x7fbf, 0x9fbf, 0xbfbf, 0xdfbf, 0xffbf};
    const uint64_t one = 0x3ff0000000000000, two = 0x4000000000000000;
    for (unsigned quiet = 0; quiet < 2; ++quiet) {
        for (unsigned i = 0; i < sizeof(controls) / sizeof(controls[0]); ++i) {
            if (!check(one, two, 0x0100, quiet, controls[i]) ||
                !check(two, one, 0, quiet, controls[i]) ||
                !check(two, two, 0x4000, quiet, controls[i]) ||
                !check(0x7ff8000000000000, one, quiet ? 0x4500 : 0x4501,
                       quiet, controls[i]) ||
                !check(one, 0xfff8000000000001, quiet ? 0x4500 : 0x4501,
                       quiet, controls[i]) ||
                !check(0x7ff8000000000001, 0xfff8000000000001,
                       quiet ? 0x4500 : 0x4501, quiet, controls[i]) ||
                !check(0, 0x8000000000000000, 0x4000, quiet, controls[i]) ||
                !check(0x8000000000000000, one, 0x0100, quiet, controls[i]) ||
                !check(0xbff0000000000000, 0, 0x0100, quiet, controls[i]) ||
                !check(one, 0xbff0000000000000, 0, quiet, controls[i]) ||
                !check(0x7ff0000000000000, one, 0, quiet, controls[i]) ||
                !check(one, 0x7ff0000000000000, 0x0100, quiet, controls[i]) ||
                !check(0xfff0000000000000, one, 0x0100, quiet, controls[i]) ||
                !check(0x7ff0000000000000, 0x7ff0000000000000,
                       0x4000, quiet, controls[i]) ||
                !check(0xfff0000000000000, 0x7ff0000000000000,
                       0x0100, quiet, controls[i]) ||
                !check(0x0010000000000000, 0, 0, quiet, controls[i]) ||
                !check(0x7fefffffffffffff, 0x7ff0000000000000,
                       0x0100, quiet, controls[i])) return 1;
        }
    }
    return 80;
}
