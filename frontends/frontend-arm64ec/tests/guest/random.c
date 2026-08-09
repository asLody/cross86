#include <intrin.h>
#include <windows.h>

extern unsigned __int64 read_random(unsigned char *success);

static int sample(unsigned __int64 (*read)(unsigned char *)) {
    unsigned __int64 first = 0;
    int successes = 0;
    int different = 0;
    for (int i = 0; i < 128; ++i) {
        unsigned char success = 0;
        unsigned __int64 value = read(&success);
        if (!success) {
            if (value != 0) {
                return -1;
            }
            continue;
        }
        if (successes++ == 0) {
            first = value;
        } else if (value != first) {
            different = 1;
        }
    }
    return successes < 2 || different;
}

int main(void) {
    int cpu[4];
    __cpuid(cpu, 1);
    if (!(cpu[2] & (1 << 30)) || !IsProcessorFeaturePresent(28)) {
        return 2;
    }
    __cpuidex(cpu, 7, 0);
    if (cpu[1] & (1 << 18)) {
        return 3;
    }
    int result = sample(read_random);
    return result > 0 ? 69 : 4;
}
