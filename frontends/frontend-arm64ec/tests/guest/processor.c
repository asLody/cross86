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
    if (info.architecture != PROCESSOR_ARCHITECTURE_AMD64 || info.level != 21 ||
        info.revision != 1) {
        return 3;
    }
    if (!IsProcessorFeaturePresent(PF_AVX_INSTRUCTIONS_AVAILABLE) ||
        !IsProcessorFeaturePresent(PF_AVX2_INSTRUCTIONS_AVAILABLE) ||
        !IsProcessorFeaturePresent(PF_SSE4_2_INSTRUCTIONS_AVAILABLE) ||
        IsProcessorFeaturePresent(PF_3DNOW_INSTRUCTIONS_AVAILABLE)) {
        return 5;
    }
    return 52;
}
