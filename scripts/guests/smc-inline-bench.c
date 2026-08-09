#define _GNU_SOURCE

#include <errno.h>
#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>

typedef int (*JitFunction)(void);

static uint64_t monotonic_ns(void) {
    struct timespec now;
    if (clock_gettime(CLOCK_MONOTONIC, &now) != 0) {
        perror("clock_gettime");
        exit(2);
    }
    return (uint64_t)now.tv_sec * UINT64_C(1000000000) + (uint64_t)now.tv_nsec;
}

static uint8_t *new_code_page(void) {
    size_t page_size = (size_t)sysconf(_SC_PAGESIZE);
    uint8_t *page = mmap(
        NULL,
        page_size,
        PROT_READ | PROT_WRITE | PROT_EXEC,
        MAP_PRIVATE | MAP_ANONYMOUS,
        -1,
        0);
    if (page == MAP_FAILED) {
        fprintf(stderr, "mmap: %s\n", strerror(errno));
        exit(2);
    }
    return page;
}

static void install_code(uint8_t *page, const uint8_t *code, size_t size) {
    memcpy(page, code, size);
    __builtin___clear_cache((char *)page, (char *)page + size);
}

static int invoke(uint8_t *code) {
    JitFunction function;
    _Static_assert(sizeof(function) == sizeof(code), "unexpected function pointer size");
    memcpy(&function, &code, sizeof(function));
    return function();
}

static void set_iterations(uint8_t *code, uint32_t iterations) {
    memcpy(code + 1, &iterations, sizeof(iterations));
}

static uint64_t run_inline(
    const char *name,
    const uint8_t *template,
    size_t size,
    uint32_t iterations,
    int expected) {
    uint8_t *code = new_code_page();
    install_code(code, template, size);
    set_iterations(code, iterations);

    uint64_t start = monotonic_ns();
    int result = invoke(code);
    uint64_t elapsed = monotonic_ns() - start;
    if (result != expected) {
        fprintf(stderr, "%s: result=%d expected=%d\n", name, result, expected);
        exit(1);
    }

    printf("%-16s iterations=%" PRIu32 " elapsed_ns=%" PRIu64 "\n",
           name, iterations, elapsed);
    return elapsed;
}

static uint64_t run_fixed(const char *name, const uint8_t *template, size_t size, int expected) {
    uint8_t *code = new_code_page();
    install_code(code, template, size);

    uint64_t start = monotonic_ns();
    int result = invoke(code);
    uint64_t elapsed = monotonic_ns() - start;
    if (result != expected) {
        fprintf(stderr, "%s: result=%d expected=%d\n", name, result, expected);
        exit(1);
    }

    printf("%-16s iterations=1 elapsed_ns=%" PRIu64 "\n", name, elapsed);
    return elapsed;
}

static uint64_t run_write_burst(uint32_t iterations) {
    static const uint8_t return_constant[] = {
        0xB8, 0x00, 0x00, 0x00, 0x00, // mov eax, imm32
        0xC3,                         // ret
    };
    uint8_t *code = new_code_page();
    install_code(code, return_constant, sizeof(return_constant));
    if (invoke(code) != 0) {
        fprintf(stderr, "write-burst: initial execution failed\n");
        exit(1);
    }

    volatile uint32_t *immediate = (volatile uint32_t *)(code + 1);
    uint64_t start = monotonic_ns();
    for (uint32_t value = 0; value < iterations; ++value) {
        *immediate = value;
    }
    int result = invoke(code);
    uint64_t elapsed = monotonic_ns() - start;
    int expected = iterations == 0 ? 0 : (int)(iterations - 1);
    if (result != expected) {
        fprintf(stderr, "write-burst: result=%d expected=%d\n", result, expected);
        exit(1);
    }

    printf("%-16s iterations=%" PRIu32 " elapsed_ns=%" PRIu64 "\n",
           "write-burst", iterations, elapsed);
    return elapsed;
}

int main(int argc, char **argv) {
    uint32_t iterations = 1000;
    if (argc == 2) {
        unsigned long parsed = strtoul(argv[1], NULL, 0);
        if (parsed == 0 || parsed > UINT32_MAX) {
            fprintf(stderr, "invalid iteration count: %s\n", argv[1]);
            return 2;
        }
        iterations = (uint32_t)parsed;
    }

    static const uint8_t same_value[] = {
        0xB9, 0x00, 0x00, 0x00, 0x00,       // mov ecx, iterations
        0xC6, 0x05, 0x01, 0x00, 0x00, 0x00, // mov byte [rip+1], 2
        0x02,
        0xB8, 0x01, 0x00, 0x00, 0x00, // mov eax, 1
        0xFF, 0xC9,                   // dec ecx
        0x75, 0xF0,                   // jnz writer
        0xC3,                         // ret
    };
    static const uint8_t alternating[] = {
        0xB9, 0x00, 0x00, 0x00, 0x00,       // mov ecx, iterations
        0xB2, 0x01,                         // mov dl, 1
        0x88, 0x15, 0x01, 0x00, 0x00, 0x00, // mov byte [rip+1], dl
        0xB8, 0x00, 0x00, 0x00, 0x00,       // mov eax, 0
        0x80, 0xF2, 0x03,                   // xor dl, 3
        0xFF, 0xC9,                         // dec ecx
        0x75, 0xEE,                         // jnz writer
        0xC3,                               // ret
    };
    static const uint8_t atomic_swap[] = {
        0xB9, 0x00, 0x00, 0x00, 0x00,       // mov ecx, iterations
        0xBA, 0x01, 0x00, 0x00, 0x00,       // mov edx, 1
        0x87, 0x15, 0x01, 0x00, 0x00, 0x00, // xchg dword [rip+1], edx
        0xB8, 0x02, 0x00, 0x00, 0x00,       // mov eax, 2
        0xFF, 0xC9,                         // dec ecx
        0x75, 0xF1,                         // jnz writer
        0xC3,                               // ret
    };
    static const uint8_t invalid_to_ret[] = {
        0xC6, 0x05, 0x05, 0x00, 0x00, 0x00, // mov byte [rip+5], 0xc3
        0xC3,
        0xB8, 0x2A, 0x00, 0x00, 0x00, // mov eax, 42
        0x0F, 0x0C,                   // invalid bytes, patched to ret
    };
    static const uint8_t unsupported_to_ret[] = {
        0xC6, 0x05, 0x05, 0x00, 0x00, 0x00, // mov byte [rip+5], 0xc3
        0xC3,
        0xB8, 0x2A, 0x00, 0x00, 0x00,             // mov eax, 42
        0x62, 0xF1, 0x7C, 0x48, 0x58, 0xC0,       // vaddps zmm0, zmm0, zmm0 -> ret
    };
    static const uint8_t length_change[] = {
        0x66, 0xC7, 0x05, 0x00, 0x00, 0x00, 0x00, // mov word [rip], 0x03eb
        0xEB, 0x03,
        0xB8, 0x01, 0x00, 0x00, 0x00, // patched to jmp +3
        0xB8, 0x02, 0x00, 0x00, 0x00, // mov eax, 2
        0xC3,
    };
    static const uint8_t self_overwrite[] = {
        0xC6, 0x05, 0xF9, 0xFF, 0xFF, 0xFF, // mov byte [rip-7], 0xc3
        0xC3,
        0xB8, 0x2A, 0x00, 0x00, 0x00, // mov eax, 42
        0xC3,
    };

    run_write_burst(iterations);
    run_inline("same-value", same_value, sizeof(same_value), iterations, 2);
    run_inline(
        "alternating",
        alternating,
        sizeof(alternating),
        iterations,
        (iterations & 1) == 0 ? 2 : 1);
    run_inline(
        "atomic-swap",
        atomic_swap,
        sizeof(atomic_swap),
        iterations,
        (iterations & 1) == 0 ? 2 : 1);
    run_fixed("invalid-to-ret", invalid_to_ret, sizeof(invalid_to_ret), 42);
    run_fixed("unsupported-to-ret", unsupported_to_ret, sizeof(unsupported_to_ret), 42);
    run_fixed("length-change", length_change, sizeof(length_change), 2);
    run_fixed("self-overwrite", self_overwrite, sizeof(self_overwrite), 42);
    return 0;
}
