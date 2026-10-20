#include <windows.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

int main(int argc, char **argv)
{
    const int64_t input = INT64_C(9007199254740993);
    int64_t output;
    int difference;
    unsigned eax = 0x15, ebx, ecx = 0, edx;
    char directory[32768];
    if (GetEnvironmentVariableA("ProgramData", directory, sizeof(directory)))
        printf("config-env ProgramData=%s\n", directory);
    if (GetEnvironmentVariableA("LOCALAPPDATA", directory, sizeof(directory)))
        printf("config-env LOCALAPPDATA=%s\n", directory);

    /* Extended preserves all integer bits through the x87 sidecar. Double
     * deliberately rounds this value. Observe guest data, not just a log. */
    __asm__ volatile("fninit; fildll %1; fistpll %0"
                     : "=m"(output) : "m"(input) : "st", "memory");
    difference = (int)(output - INT64_C(9007199254740992));
    __asm__ volatile("cpuid" : "+a"(eax), "=b"(ebx), "+c"(ecx), "=d"(edx));
    printf("config: precision=%s difference=%d tsc=%u/%u counter=%u\n",
           difference == 1 ? "Extended" : difference == 0 ? "Double" : "invalid",
           difference, ebx, eax, ecx);

    if (argc != 3) return 2;
    if (!strcmp(argv[1], "Extended") && difference != 1) return 3;
    if (!strcmp(argv[1], "Double") && difference != 0) return 4;
    if (!strcmp(argv[2], "raw") && (eax != 0 || ebx != 0 || ecx != 0)) return 5;
    if (!strcmp(argv[2], "scaled") && (!eax || !ebx || !ecx ||
        (uint64_t)ecx * ebx / eax < UINT64_C(1000000000))) return 6;
    return 81;
}
