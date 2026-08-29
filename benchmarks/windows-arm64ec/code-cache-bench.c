#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <windows.h>

enum {
    TINY_BYTES = 16,
    TINY_COUNT = 32768,
    SMALL_BYTES = 64,
    SMALL_COUNT = 8192,
    MEDIUM_BYTES = 256,
    MEDIUM_COUNT = 4096,
    HEAVY_BYTES = 512,
    HEAVY_COUNT = 4096,
    PRESSURE_BYTES = 512,
    PRESSURE_COUNT = 65536,
    MEMORY_BYTES = 64,
    MEMORY_COUNT = 8192,
    BRANCH_BYTES = 128,
    BRANCH_COUNT = 4096,
    CALL_BYTES = 64,
    CALL_COUNT = 4096,
    MIXED_COUNT = TINY_COUNT + SMALL_COUNT + MEDIUM_COUNT + HEAVY_COUNT +
                  MEMORY_COUNT + BRANCH_COUNT + CALL_COUNT,
};

_Static_assert((MIXED_COUNT & (MIXED_COUNT - 1)) == 0, "mixed entry count must be a power of two");

extern const unsigned char code_cache_bench_tiny[];
extern const unsigned char code_cache_bench_small[];
extern const unsigned char code_cache_bench_medium[];
extern const unsigned char code_cache_bench_heavy[];
extern const unsigned char code_cache_bench_pressure[];
extern const unsigned char code_cache_bench_memory[];
extern const unsigned char code_cache_bench_branch[];
extern const unsigned char code_cache_bench_call[];

typedef uint32_t (*target_fn)(void);

typedef struct {
    const char *name;
    const unsigned char *entries;
    uint32_t entry_bytes;
    uint32_t entry_count;
} Scenario;

static const Scenario mixed_groups[] = {
    {"tiny", code_cache_bench_tiny, TINY_BYTES, TINY_COUNT},
    {"small", code_cache_bench_small, SMALL_BYTES, SMALL_COUNT},
    {"medium", code_cache_bench_medium, MEDIUM_BYTES, MEDIUM_COUNT},
    {"heavy", code_cache_bench_heavy, HEAVY_BYTES, HEAVY_COUNT},
    {"memory", code_cache_bench_memory, MEMORY_BYTES, MEMORY_COUNT},
    {"branch", code_cache_bench_branch, BRANCH_BYTES, BRANCH_COUNT},
    {"call", code_cache_bench_call, CALL_BYTES, CALL_COUNT},
};

static const Scenario scenarios[] = {
    {"tiny", code_cache_bench_tiny, TINY_BYTES, TINY_COUNT},
    {"small", code_cache_bench_small, SMALL_BYTES, SMALL_COUNT},
    {"medium", code_cache_bench_medium, MEDIUM_BYTES, MEDIUM_COUNT},
    {"heavy", code_cache_bench_heavy, HEAVY_BYTES, HEAVY_COUNT},
    {"memory", code_cache_bench_memory, MEMORY_BYTES, MEMORY_COUNT},
    {"branch", code_cache_bench_branch, BRANCH_BYTES, BRANCH_COUNT},
    {"call", code_cache_bench_call, CALL_BYTES, CALL_COUNT},
    {"mixed", NULL, 0, MIXED_COUNT},
    {"pressure", code_cache_bench_pressure, PRESSURE_BYTES, PRESSURE_COUNT},
};

static target_fn mixed_target_storage[MIXED_COUNT];

static uint64_t counter_ticks(void) {
    LARGE_INTEGER value;
    QueryPerformanceCounter(&value);
    return (uint64_t)value.QuadPart;
}

static void warm_cpu(uint64_t frequency) {
    volatile uint64_t value = 0x9e3779b97f4a7c15ull;
    const uint64_t end = counter_ticks() + frequency / 10;
    do {
        for (unsigned round = 0; round < 256; ++round) {
            value ^= value << 7;
            value ^= value >> 9;
            value *= 0xd6e8feb86659fd93ull;
        }
    } while (counter_ticks() < end);
    (void)value;
}

static const Scenario *find_scenario(const char *name) {
    for (size_t index = 0; index < sizeof(scenarios) / sizeof(scenarios[0]); ++index) {
        if (strcmp(name, scenarios[index].name) == 0) {
            return &scenarios[index];
        }
    }
    return NULL;
}

static target_fn resolve_mixed_target(uint32_t selected) {
    for (size_t group = 0; group < sizeof(mixed_groups) / sizeof(mixed_groups[0]); ++group) {
        const Scenario *scenario = &mixed_groups[group];
        if (selected < scenario->entry_count) {
            return (target_fn)(uintptr_t)(scenario->entries + selected * scenario->entry_bytes);
        }
        selected -= scenario->entry_count;
    }
    return NULL;
}

static int make_mixed_targets(uint64_t count) {
    for (uint64_t index = 0; index < count; ++index) {
        const uint32_t selected = (uint32_t)(index * 40503u + 17u) & (MIXED_COUNT - 1);
        target_fn target = resolve_mixed_target(selected);
        if (!target) {
            return 0;
        }
        mixed_target_storage[index] = target;
    }
    return 1;
}

static uint64_t parse_count(int argc, char **argv, const Scenario *scenario) {
    if (argc == 2) {
        return scenario->entry_count;
    }
    if (argc != 3) {
        fprintf(stderr, "usage: %s SCENARIO [target-count]\n", argv[0]);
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
        fprintf(stderr, "usage: %s SCENARIO [target-count]\n", argv[0]);
        return 2;
    }
    const Scenario *scenario = find_scenario(argv[1]);
    if (!scenario) {
        fprintf(stderr, "unknown scenario: %s\n", argv[1]);
        return 2;
    }
    const uint64_t count = parse_count(argc, argv, scenario);
    target_fn *mixed_targets = NULL;
    if (!scenario->entries) {
        if (!make_mixed_targets(count)) {
            return 2;
        }
        mixed_targets = mixed_target_storage;
    }
    LARGE_INTEGER frequency;
    QueryPerformanceFrequency(&frequency);
    warm_cpu((uint64_t)frequency.QuadPart);

    uint64_t checksum = 0;
    const uint64_t begin = counter_ticks();
    for (uint64_t index = 0; index < count; ++index) {
        target_fn target = mixed_targets
                               ? mixed_targets[index]
                               : (target_fn)(uintptr_t)(scenario->entries +
                                                       index * scenario->entry_bytes);
        checksum += target();
    }
    const uint64_t end = counter_ticks();
    const double elapsed_ms =
        (double)(end - begin) * 1000.0 / (double)frequency.QuadPart;

    printf("{\"scenario\":\"%s\",\"targets\":%" PRIu64
           ",\"first_use_ms\":%.3f,\"checksum\":%" PRIu64 "}\n",
           scenario->name, count, elapsed_ms, checksum);
    return checksum == count ? 0 : 1;
}
