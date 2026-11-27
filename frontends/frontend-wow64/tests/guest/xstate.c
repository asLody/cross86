#include <stdint.h>
#include <string.h>
#include <windows.h>

static volatile LONG gp_hits;
static volatile uintptr_t gp_ip;

static LONG CALLBACK gp_handler(EXCEPTION_POINTERS *pointers)
{
    if (pointers->ExceptionRecord->ExceptionCode == EXCEPTION_PRIV_INSTRUCTION &&
        pointers->ContextRecord->Eip == (DWORD)gp_ip)
    {
        InterlockedIncrement(&gp_hits);
        pointers->ContextRecord->Eip += 3;
        return EXCEPTION_CONTINUE_EXECUTION;
    }
    return EXCEPTION_CONTINUE_SEARCH;
}

static void cpuid_query(uint32_t leaf, uint32_t subleaf, uint32_t out[4])
{
    __asm__ __volatile__(
        "cpuid"
        : "=a"(out[0]), "=b"(out[1]), "=c"(out[2]), "=d"(out[3])
        : "a"(leaf), "c"(subleaf));
}

struct vec_pair {
    uint32_t in0[4];
    uint32_t in1[4];
    uint32_t out0[4];
    uint32_t out1[4];
};

int main(void)
{
    static unsigned char raw[2048];
    unsigned char *area = (unsigned char *)(((uintptr_t)raw + 63u) & ~(uintptr_t)63u);

    struct vec_pair vecs = {
        {0x01020304u, 0x05060708u, 0x090a0b0cu, 0x0d0e0f10u},
        {0xa1a2a3a4u, 0xb1b2b3b4u, 0xc1c2c3c4u, 0xd1d2d3d4u},
        {0},
        {0},
    };

    memset(area, 0, 1024);
    __asm__ __volatile__(
        "movdqu 0(%1), %%xmm0\n\t"
        "movdqu 16(%1), %%xmm1\n\t"
        "fxsave (%0)\n\t"
        "pxor %%xmm0, %%xmm0\n\t"
        "pxor %%xmm1, %%xmm1\n\t"
        "fxrstor (%0)\n\t"
        "movdqu %%xmm0, 32(%1)\n\t"
        "movdqu %%xmm1, 48(%1)\n\t"
        :
        : "r"(area), "r"(&vecs)
        : "xmm0", "xmm1", "memory");
    if (memcmp(vecs.in0, vecs.out0, 16) != 0 || memcmp(vecs.in1, vecs.out1, 16) != 0)
        return 1;

    uint32_t leaf1[4] = {0};
    cpuid_query(1, 0, leaf1);
    if ((leaf1[2] & (1u << 27)) != 0)
    {
        memset(area, 0, 1024);
        memset(vecs.out0, 0, sizeof(vecs.out0));
        memset(vecs.out1, 0, sizeof(vecs.out1));
        __asm__ __volatile__(
            "movdqu 0(%1), %%xmm0\n\t"
            "movdqu 16(%1), %%xmm1\n\t"
            "movl $7, %%eax\n\t"
            "xorl %%edx, %%edx\n\t"
            ".byte 0x0f, 0xae, 0x21\n\t"
            "pxor %%xmm0, %%xmm0\n\t"
            "pxor %%xmm1, %%xmm1\n\t"
            "movl $7, %%eax\n\t"
            "xorl %%edx, %%edx\n\t"
            ".byte 0x0f, 0xae, 0x29\n\t"
            "movdqu %%xmm0, 32(%1)\n\t"
            "movdqu %%xmm1, 48(%1)\n\t"
            :
            : "c"(area), "r"(&vecs)
            : "eax", "edx", "xmm0", "xmm1", "memory");
        if (memcmp(vecs.in0, vecs.out0, 16) != 0 || memcmp(vecs.in1, vecs.out1, 16) != 0)
            return 2;
        uint64_t xstate_bv = 0;
        memcpy(&xstate_bv, area + 0x200, sizeof(xstate_bv));
        if ((xstate_bv & 2u) == 0)
            return 3;

        PVOID registration = AddVectoredExceptionHandler(1, gp_handler);
        if (!registration)
            return 4;
        unsigned char *misaligned = area + 16;
        __asm__ __volatile__(
            "movl $1f, %0\n\t"
            "movl $7, %%eax\n\t"
            "xorl %%edx, %%edx\n\t"
            "1:\n\t"
            ".byte 0x0f, 0xae, 0x21\n\t"
            : "=m"(gp_ip)
            : "c"(misaligned)
            : "eax", "edx", "memory");
        RemoveVectoredExceptionHandler(registration);
        if (gp_hits != 1)
            return 5;
    }

    return 82;
}
