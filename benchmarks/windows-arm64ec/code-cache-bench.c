#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <windows.h>

enum {
    TARGET_BYTES = 16,
    TARGET_COUNT = 32768,
};

extern const unsigned char code_cache_bench_targets[];

typedef uint32_t (*target_fn)(void);

static uint64_t counter_ticks(void) {
    LARGE_INTEGER value;
    QueryPerformanceCounter(&value);
    return (uint64_t)value.QuadPart;
}

static uint64_t parse_count(int argc, char **argv) {
    if (argc == 1) {
        return TARGET_COUNT;
    }
    if (argc != 2) {
        fprintf(stderr, "usage: %s [target-count]\n", argv[0]);
        ExitProcess(2);
    }
    char *end = NULL;
    unsigned long long value = strtoull(argv[1], &end, 10);
    if (!end || *end != '\0' || value == 0 || value > TARGET_COUNT) {
        fprintf(stderr, "target-count must be in [1, %u]\n", TARGET_COUNT);
        ExitProcess(2);
    }
    return (uint64_t)value;
}

int main(int argc, char **argv) {
    const uint64_t count = parse_count(argc, argv);
    LARGE_INTEGER frequency;
    QueryPerformanceFrequency(&frequency);

    uint64_t checksum = 0;
    const uint64_t begin = counter_ticks();
    for (uint64_t index = 0; index < count; ++index) {
        const unsigned char *entry = code_cache_bench_targets + index * TARGET_BYTES;
        checksum += ((target_fn)(uintptr_t)entry)();
    }
    const uint64_t end = counter_ticks();
    const double elapsed_ms =
        (double)(end - begin) * 1000.0 / (double)frequency.QuadPart;

    printf("{\"targets\":%" PRIu64 ",\"first_use_ms\":%.3f,\"checksum\":%" PRIu64 "}\n",
           count, elapsed_ms, checksum);
    return checksum == count ? 0 : 1;
}
