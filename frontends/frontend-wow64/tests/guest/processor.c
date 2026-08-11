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

static int bit(int value, unsigned int index)
{
    return ((unsigned int)value >> index) & 1;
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

    for (ULONG feature = 0; feature <= PF_BMI2_INSTRUCTIONS_AVAILABLE; ++feature) {
        if (!!present(feature) != expected_feature(feature, leaf1, leaf7, extended))
            return 5;
    }
    return 74;
}
