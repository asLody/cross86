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
    FAULT_BYTES = 64,
    FAULT_COUNT = 256,
    FAULT_OFFSET = 3,
    FAULT_LENGTH = 3,
    FAULT_DIV_OFFSET = 10,
    FAULT_CALL_OFFSET = 11,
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
extern const unsigned char code_cache_bench_fault[];
extern const unsigned char code_cache_bench_fault_store[];
extern const unsigned char code_cache_bench_fault_div[];
extern const unsigned char code_cache_bench_fault_call[];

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
    {"fault-load", code_cache_bench_fault, FAULT_BYTES, FAULT_COUNT},
    {"fault-store", code_cache_bench_fault_store, FAULT_BYTES, FAULT_COUNT},
    {"fault-div", code_cache_bench_fault_div, FAULT_BYTES, FAULT_COUNT},
    {"fault-call", code_cache_bench_fault_call, FAULT_BYTES, FAULT_COUNT},
    {"mixed", NULL, 0, MIXED_COUNT},
    {"pressure", code_cache_bench_pressure, PRESSURE_BYTES, PRESSURE_COUNT},
};

static target_fn mixed_target_storage[MIXED_COUNT];
static unsigned char mixed_seen[MIXED_COUNT];

static int resume_fault(CONTEXT *context, uintptr_t rip, const unsigned char *entries,
                        uint32_t offset) {
    const uintptr_t start = (uintptr_t)entries;
    const uintptr_t end = start + FAULT_BYTES * FAULT_COUNT;
    if (rip < start || rip >= end || (rip - start) % FAULT_BYTES != offset) {
        return 0;
    }
    context->Rip += FAULT_LENGTH;
    return 1;
}

static LONG WINAPI fault_handler(EXCEPTION_POINTERS *exception) {
    if (!exception || !exception->ExceptionRecord || !exception->ContextRecord) {
        return EXCEPTION_CONTINUE_SEARCH;
    }
    const uintptr_t rip = (uintptr_t)exception->ContextRecord->Rip;
    const DWORD code = exception->ExceptionRecord->ExceptionCode;
    if (code == EXCEPTION_ACCESS_VIOLATION &&
        (resume_fault(exception->ContextRecord, rip, code_cache_bench_fault, FAULT_OFFSET) ||
         resume_fault(exception->ContextRecord, rip, code_cache_bench_fault_store, FAULT_OFFSET) ||
         resume_fault(exception->ContextRecord, rip, code_cache_bench_fault_call,
                      FAULT_CALL_OFFSET))) {
        return EXCEPTION_CONTINUE_EXECUTION;
    }
    if (code == EXCEPTION_INT_DIVIDE_BY_ZERO &&
        resume_fault(exception->ContextRecord, rip, code_cache_bench_fault_div,
                     FAULT_DIV_OFFSET)) {
        return EXCEPTION_CONTINUE_EXECUTION;
    }
    return EXCEPTION_CONTINUE_SEARCH;
}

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

static target_fn resolve_mixed_target(uint32_t selected, size_t *group_index) {
    for (size_t group = 0; group < sizeof(mixed_groups) / sizeof(mixed_groups[0]); ++group) {
        const Scenario *scenario = &mixed_groups[group];
        if (selected < scenario->entry_count) {
            *group_index = group;
            return (target_fn)(uintptr_t)(scenario->entries + selected * scenario->entry_bytes);
        }
        selected -= scenario->entry_count;
    }
    return NULL;
}

static int make_mixed_targets(uint64_t count) {
    uint32_t group_counts[sizeof(mixed_groups) / sizeof(mixed_groups[0])] = {0};
    memset(mixed_seen, 0, sizeof(mixed_seen));
    for (uint64_t index = 0; index < count; ++index) {
        const uint32_t selected = (uint32_t)(index * 40503u + 17u) & (MIXED_COUNT - 1);
        if (mixed_seen[selected]) {
            return 0;
        }
        mixed_seen[selected] = 1;
        size_t group = 0;
        target_fn target = resolve_mixed_target(selected, &group);
        if (!target) {
            return 0;
        }
        ++group_counts[group];
        mixed_target_storage[index] = target;
    }
    if (count == MIXED_COUNT) {
        for (size_t group = 0; group < sizeof(mixed_groups) / sizeof(mixed_groups[0]); ++group) {
            if (group_counts[group] != mixed_groups[group].entry_count) {
                return 0;
            }
        }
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
    PVOID exception_handler = NULL;
    if (scenario->entries == code_cache_bench_fault ||
        scenario->entries == code_cache_bench_fault_store ||
        scenario->entries == code_cache_bench_fault_div ||
        scenario->entries == code_cache_bench_fault_call) {
        exception_handler = AddVectoredExceptionHandler(1, fault_handler);
        if (!exception_handler) {
            return 2;
        }
    }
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
    if (exception_handler) {
        RemoveVectoredExceptionHandler(exception_handler);
    }
    return checksum == count ? 0 : 1;
}
