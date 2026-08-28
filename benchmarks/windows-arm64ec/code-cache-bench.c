#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <windows.h>

enum {
    TINY_BYTES = 16,
    TINY_COUNT = 32768,
    HEAVY_BYTES = 512,
    HEAVY_COUNT = 4096,
    MEMORY_BYTES = 64,
    MEMORY_COUNT = 8192,
};

extern const unsigned char code_cache_bench_tiny[];
extern const unsigned char code_cache_bench_heavy[];
extern const unsigned char code_cache_bench_memory[];

typedef uint32_t (*target_fn)(void);

typedef struct {
    const char *name;
    const unsigned char *entries;
    uint32_t entry_bytes;
    uint32_t entry_count;
} Scenario;

static const Scenario scenarios[] = {
    {"tiny", code_cache_bench_tiny, TINY_BYTES, TINY_COUNT},
    {"heavy", code_cache_bench_heavy, HEAVY_BYTES, HEAVY_COUNT},
    {"memory", code_cache_bench_memory, MEMORY_BYTES, MEMORY_COUNT},
};

static uint64_t counter_ticks(void) {
    LARGE_INTEGER value;
    QueryPerformanceCounter(&value);
    return (uint64_t)value.QuadPart;
}

static const Scenario *find_scenario(const char *name) {
    for (size_t index = 0; index < sizeof(scenarios) / sizeof(scenarios[0]); ++index) {
        if (strcmp(name, scenarios[index].name) == 0) {
            return &scenarios[index];
        }
    }
    return NULL;
}

static uint64_t parse_count(int argc, char **argv, const Scenario *scenario) {
    if (argc == 2) {
        return scenario->entry_count;
    }
    if (argc != 3) {
        fprintf(stderr, "usage: %s {tiny|heavy|memory} [target-count]\n", argv[0]);
        ExitProcess(2);
    }
    char *end = NULL;
    unsigned long long value = strtoull(argv[2], &end, 10);
    if (!end || *end != '\0' || value == 0 || value > scenario->entry_count) {
        fprintf(stderr, "target-count must be in [1, %u]\n", scenario->entry_count);
        ExitProcess(2);
    }
    return (uint64_t)value;
}

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: %s {tiny|heavy|memory} [target-count]\n", argv[0]);
        return 2;
    }
    const Scenario *scenario = find_scenario(argv[1]);
    if (!scenario) {
        fprintf(stderr, "unknown scenario: %s\n", argv[1]);
        return 2;
    }
    const uint64_t count = parse_count(argc, argv, scenario);
    LARGE_INTEGER frequency;
    QueryPerformanceFrequency(&frequency);

    uint64_t checksum = 0;
    const uint64_t begin = counter_ticks();
    for (uint64_t index = 0; index < count; ++index) {
        const unsigned char *entry = scenario->entries + index * scenario->entry_bytes;
        checksum += ((target_fn)(uintptr_t)entry)();
    }
    const uint64_t end = counter_ticks();
    const double elapsed_ms =
        (double)(end - begin) * 1000.0 / (double)frequency.QuadPart;

    printf("{\"scenario\":\"%s\",\"targets\":%" PRIu64
           ",\"first_use_ms\":%.3f,\"checksum\":%" PRIu64 "}\n",
           scenario->name, count, elapsed_ms, checksum);
    return checksum == count ? 0 : 1;
}
