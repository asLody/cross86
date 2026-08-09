#include <windows.h>
#include <winternl.h>

typedef struct {
    USHORT architecture;
    USHORT level;
    USHORT revision;
    USHORT maximum_processors;
    ULONG feature_bits;
} CPU_INFORMATION;

int main(void) {
    CPU_INFORMATION info = {0};
    if (NtQuerySystemInformation(SystemProcessorInformation, &info, sizeof(info), NULL) < 0) {
        return 2;
    }
    if (info.architecture != PROCESSOR_ARCHITECTURE_AMD64 || info.level == 0 ||
        info.revision == 0) {
        return 3;
    }

    const ULONG required_bits =
        0x00002000u | 0x01000000u | 0x02000000u | 0x40000000u | 0x80000000u;
    if ((info.feature_bits & required_bits) != required_bits) {
        return 4;
    }
    if (!IsProcessorFeaturePresent(PF_AVX_INSTRUCTIONS_AVAILABLE) ||
        !IsProcessorFeaturePresent(PF_AVX2_INSTRUCTIONS_AVAILABLE) ||
        !IsProcessorFeaturePresent(PF_SSE4_2_INSTRUCTIONS_AVAILABLE) ||
        !IsProcessorFeaturePresent(60) ||
        IsProcessorFeaturePresent(PF_3DNOW_INSTRUCTIONS_AVAILABLE)) {
        return 5;
    }
    return 52;
}
