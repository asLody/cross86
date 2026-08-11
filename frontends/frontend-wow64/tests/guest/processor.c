#include <intrin.h>
#include <stdint.h>
#include <windows.h>
#include <winternl.h>

typedef struct {
    USHORT architecture;
    USHORT level;
    USHORT revision;
    USHORT maximum_processors;
    ULONG feature_bits;
} CPU_INFORMATION;

typedef NTSTATUS(NTAPI *query_system_information_fn)(
    SYSTEM_INFORMATION_CLASS, void *, ULONG, ULONG *);
typedef BOOLEAN(NTAPI *is_feature_present_fn)(ULONG);

#define CPU_FEATURE_VME 0x00000005u
#define CPU_FEATURE_TSC 0x00000002u
#define CPU_FEATURE_CMOV 0x00000008u
#define CPU_FEATURE_PGE 0x00000014u
#define CPU_FEATURE_PSE 0x00000024u
#define CPU_FEATURE_MTRR 0x00000040u
#define CPU_FEATURE_CX8 0x00000080u
#define CPU_FEATURE_MMX 0x00000100u
#define CPU_FEATURE_X86 0x00000200u
#define CPU_FEATURE_PAT 0x00000400u
#define CPU_FEATURE_FXSR 0x00000800u
#define CPU_FEATURE_SEP 0x00001000u
#define CPU_FEATURE_SSE 0x00002000u
#define CPU_FEATURE_3DNOW 0x00004000u
#define CPU_FEATURE_SSSE3 0x00008000u
#define CPU_FEATURE_SSE2 0x00010000u
#define CPU_FEATURE_SSE3 0x00080000u
#define CPU_FEATURE_CX128 0x00100000u
#define CPU_FEATURE_PAE 0x00200000u
#define CPU_FEATURE_DAZ 0x00400000u
#define CPU_FEATURE_XSAVE 0x00800000u
#define CPU_FEATURE_SSE41 0x01000000u
#define CPU_FEATURE_SSE42 0x02000000u
#define CPU_FEATURE_RDFS 0x10000000u
#define CPU_FEATURE_NX 0x20000000u
#define CPU_FEATURE_AVX 0x40000000u
#define CPU_FEATURE_AVX2 0x80000000u

static int bit(int value, unsigned int index)
{
    return ((unsigned int)value >> index) & 1;
}

static void add_feature(ULONG *features, int present, ULONG feature)
{
    if (present)
        *features |= feature;
}

static ULONG expected_feature_bits(
    const int leaf1[4], const int leaf7[4], const int extended[4])
{
    ULONG features = CPU_FEATURE_X86 | CPU_FEATURE_DAZ;
    add_feature(&features, bit(leaf1[3], 1), CPU_FEATURE_VME);
    add_feature(&features, bit(leaf1[3], 4), CPU_FEATURE_TSC);
    add_feature(&features, bit(leaf1[3], 15), CPU_FEATURE_CMOV);
    add_feature(&features, bit(leaf1[3], 13), CPU_FEATURE_PGE);
    add_feature(
        &features, bit(leaf1[3], 3) || bit(extended[3], 3), CPU_FEATURE_PSE);
    add_feature(&features, bit(leaf1[3], 12), CPU_FEATURE_MTRR);
    add_feature(&features, bit(leaf1[3], 8), CPU_FEATURE_CX8);
    add_feature(&features, bit(leaf1[3], 23), CPU_FEATURE_MMX);
    add_feature(&features, bit(leaf1[3], 16), CPU_FEATURE_PAT);
    add_feature(&features, bit(leaf1[3], 24), CPU_FEATURE_FXSR);
    add_feature(&features, bit(leaf1[3], 11), CPU_FEATURE_SEP);
    add_feature(&features, bit(leaf1[3], 25), CPU_FEATURE_SSE);
    add_feature(&features, bit(extended[3], 31), CPU_FEATURE_3DNOW);
    add_feature(&features, bit(leaf1[2], 9), CPU_FEATURE_SSSE3);
    add_feature(&features, bit(leaf1[3], 26), CPU_FEATURE_SSE2);
    add_feature(&features, bit(leaf1[2], 0), CPU_FEATURE_SSE3);
    add_feature(&features, bit(leaf1[2], 13), CPU_FEATURE_CX128);
    add_feature(&features, bit(leaf1[3], 6), CPU_FEATURE_PAE);
    add_feature(&features, bit(leaf1[2], 27), CPU_FEATURE_XSAVE);
    add_feature(&features, bit(leaf1[2], 19), CPU_FEATURE_SSE41);
    add_feature(&features, bit(leaf1[2], 20), CPU_FEATURE_SSE42);
    add_feature(&features, bit(leaf7[1], 0), CPU_FEATURE_RDFS);
    add_feature(&features, bit(extended[3], 20), CPU_FEATURE_NX);
    add_feature(&features, bit(leaf1[2], 28), CPU_FEATURE_AVX);
    add_feature(&features, bit(leaf7[1], 5), CPU_FEATURE_AVX2);
    return features;
}

static int expected_feature(
    ULONG feature, const int leaf1[4], const int leaf7[4], const int extended[4])
{
    switch (feature) {
    case PF_COMPARE_EXCHANGE_DOUBLE:
        return bit(leaf1[3], 8);
    case PF_MMX_INSTRUCTIONS_AVAILABLE:
        return bit(leaf1[3], 23);
    case PF_XMMI_INSTRUCTIONS_AVAILABLE:
        return bit(leaf1[3], 25);
    case PF_3DNOW_INSTRUCTIONS_AVAILABLE:
        return bit(extended[3], 31);
    case PF_RDTSC_INSTRUCTION_AVAILABLE:
        return bit(leaf1[3], 4);
    case PF_PAE_ENABLED:
        return bit(leaf1[3], 6);
    case PF_XMMI64_INSTRUCTIONS_AVAILABLE:
        return bit(leaf1[3], 26);
    case PF_SSE_DAZ_MODE_AVAILABLE:
        return 1;
    case PF_NX_ENABLED:
        return bit(extended[3], 20);
    case PF_SSE3_INSTRUCTIONS_AVAILABLE:
        return bit(leaf1[2], 0);
    case PF_COMPARE_EXCHANGE128:
        return bit(leaf1[2], 13);
    case PF_XSAVE_ENABLED:
        return bit(leaf1[2], 27);
    case PF_RDWRFSGSBASE_AVAILABLE:
        return bit(leaf7[1], 0);
    case PF_FASTFAIL_AVAILABLE:
        return 1;
    case PF_RDRAND_INSTRUCTION_AVAILABLE:
        return bit(leaf1[2], 30);
    case PF_RDTSCP_INSTRUCTION_AVAILABLE:
        return bit(extended[3], 27);
    case PF_RDPID_INSTRUCTION_AVAILABLE:
        return bit(leaf7[2], 22);
    case PF_SSSE3_INSTRUCTIONS_AVAILABLE:
        return bit(leaf1[2], 9);
    case PF_SSE4_1_INSTRUCTIONS_AVAILABLE:
        return bit(leaf1[2], 19);
    case PF_SSE4_2_INSTRUCTIONS_AVAILABLE:
        return bit(leaf1[2], 20);
    case PF_AVX_INSTRUCTIONS_AVAILABLE:
        return bit(leaf1[2], 28);
    case PF_AVX2_INSTRUCTIONS_AVAILABLE:
        return bit(leaf7[1], 5);
    case PF_ERMS_AVAILABLE:
        return bit(leaf7[1], 9);
    case PF_BMI2_INSTRUCTIONS_AVAILABLE:
        return bit(leaf7[1], 8);
    default:
        return 0;
    }
}

int main(void)
{
    HMODULE ntdll = GetModuleHandleW(L"ntdll.dll");
    query_system_information_fn query =
        (query_system_information_fn)GetProcAddress(ntdll, "NtQuerySystemInformation");
    is_feature_present_fn present =
        (is_feature_present_fn)GetProcAddress(ntdll, "NtWow64IsProcessorFeaturePresent");
    if (!query || !present)
        return 1;

    int leaf1[4], leaf7[4], extended[4];
    __cpuidex(leaf1, 1, 0);
    __cpuidex(leaf7, 7, 0);
    __cpuidex(extended, 0x80000001, 0);

    CPU_INFORMATION info = {0};
    if (query((SYSTEM_INFORMATION_CLASS)1, &info, sizeof(info), 0) < 0)
        return 2;
    if (info.architecture != PROCESSOR_ARCHITECTURE_INTEL)
        return 3;

    unsigned int identifier = (unsigned int)leaf1[0];
    unsigned int level = ((identifier >> 8) & 0xf) + ((identifier >> 20) & 0xff);
    unsigned int revision =
        ((identifier & 0xf0000) >> 4) | ((identifier & 0xf0) << 4) | (identifier & 0xf);
    if (info.level != level || info.revision != revision)
        return 4;
    if (info.feature_bits != expected_feature_bits(leaf1, leaf7, extended))
        return 5;
    if (!bit(leaf1[2], 12) || !bit(leaf1[2], 28) ||
        !bit(leaf7[1], 3) || !bit(leaf7[1], 8))
        return 6;
    if (bit(extended[3], 31))
        return 7;

    for (ULONG feature = 0; feature <= PF_BMI2_INSTRUCTIONS_AVAILABLE; ++feature) {
        if (!!present(feature) != expected_feature(feature, leaf1, leaf7, extended))
            return 8;
    }
    return 74;
}
