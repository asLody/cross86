#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <emmintrin.h>
#include <immintrin.h>
#include <intrin.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if !defined(_M_X64) && !defined(__x86_64__)
#error translator-bench must be built as an x64 PE image
#endif

#if defined(__clang__) || defined(__GNUC__)
#define NOINLINE __attribute__((noinline))
#else
#define NOINLINE __declspec(noinline)
#endif

typedef uint64_t (*bench_fn)(uint64_t iterations);
uint64_t bench_x87_arithmetic(uint64_t iterations);
uint64_t bench_x87_stack(uint64_t iterations);
uint64_t bench_x87_transcendental(uint64_t iterations);

typedef uint64_t (*native_leaf_fn)(uint64_t value);
typedef uint64_t (*native_args_fn)(
    uint64_t a0, uint64_t a1, uint64_t a2, uint64_t a3,
    uint64_t a4, uint64_t a5, uint64_t a6, uint64_t a7
);
typedef uint64_t (*native_roundtrip_fn)(bench_fn callback, uint64_t value);
typedef uint64_t (*native_callback_loop_fn)(
    bench_fn callback, uint64_t value, uint64_t iterations
);

static volatile uint64_t g_sink;
static const char *g_engine = "unknown";
static unsigned g_threads = 4;
static native_leaf_fn g_native_leaf;
static native_leaf_fn g_native_leaf_alt;
static native_args_fn g_native_args;
static native_roundtrip_fn g_native_roundtrip;
static native_callback_loop_fn g_native_callback_loop;
static native_leaf_fn g_native_exit;
// Jump targets of the import-style stubs in translator-bench-x64.S.
native_leaf_fn g_native_stub_leaf_target;
native_leaf_fn g_native_stub_exit_target;
uint64_t bench_native_stub_leaf(uint64_t value);
uint64_t bench_native_stub_exit(uint64_t value);

static int load_native_helper(void) {
    HMODULE module = LoadLibraryW(L"translator-bench-native.dll");
    if (!module) {
        return 0;
    }
    g_native_leaf = (native_leaf_fn)GetProcAddress(module, "cross86_bench_native_leaf");
    g_native_leaf_alt =
        (native_leaf_fn)GetProcAddress(module, "cross86_bench_native_leaf_alt");
    g_native_args = (native_args_fn)GetProcAddress(module, "cross86_bench_native_args");
    g_native_roundtrip =
        (native_roundtrip_fn)GetProcAddress(module, "cross86_bench_native_roundtrip");
    g_native_callback_loop = (native_callback_loop_fn)GetProcAddress(
        module, "cross86_bench_native_callback_loop"
    );
    g_native_exit = (native_leaf_fn)GetProcAddress(module, "cross86_bench_native_exit");
    g_native_stub_leaf_target = g_native_leaf;
    g_native_stub_exit_target = g_native_exit;
    return g_native_leaf && g_native_leaf_alt && g_native_args && g_native_roundtrip &&
           g_native_callback_loop && g_native_exit;
}

static uint64_t qpc_ns(LARGE_INTEGER ticks, LARGE_INTEGER frequency) {
    return (uint64_t)(((__int128)ticks.QuadPart * 1000000000) / frequency.QuadPart);
}

static uint64_t filetime_100ns(FILETIME value) {
    ULARGE_INTEGER result;
    result.LowPart = value.dwLowDateTime;
    result.HighPart = value.dwHighDateTime;
    return result.QuadPart;
}

static NOINLINE uint64_t bench_noop(uint64_t iterations) {
    uint64_t value = g_sink;
    for (uint64_t i = 0; i < iterations; ++i) {
        _ReadWriteBarrier();
        value += i & 1;
    }
    g_sink = value;
    return value;
}

static NOINLINE uint64_t bench_integer(uint64_t iterations) {
    uint64_t a = 0x9e3779b97f4a7c15ULL;
    uint64_t b = 0xd1b54a32d192ed03ULL;
    for (uint64_t i = 0; i < iterations; ++i) {
        a ^= _rotl64(b + i, 17);
        b += (a ^ (a >> 29)) * 0x94d049bb133111ebULL;
        a = _rotl64(a, 31) + b;
    }
    g_sink = a ^ b;
    return a ^ b;
}

static NOINLINE uint64_t bench_division(uint64_t iterations) {
    uint64_t value = 0xfedcba9876543211ULL;
    for (uint64_t i = 0; i < iterations; ++i) {
        uint64_t divisor = ((i * 0x9e3779b9U) | 1U) & 0x7fffffffU;
        value = value / divisor + value % divisor + i + 1;
        value ^= value << 13;
    }
    g_sink = value;
    return value;
}

#define DEFINE_TARGET(n, c) \
    static NOINLINE uint64_t target_##n(uint64_t value) { \
        return _rotl64(value ^ (c##ULL), n + 1) + (c##ULL); \
    }

DEFINE_TARGET(0, 0x243f6a8885a308d3)
DEFINE_TARGET(1, 0x13198a2e03707344)
DEFINE_TARGET(2, 0xa4093822299f31d0)
DEFINE_TARGET(3, 0x082efa98ec4e6c89)
DEFINE_TARGET(4, 0x452821e638d01377)
DEFINE_TARGET(5, 0xbe5466cf34e90c6c)
DEFINE_TARGET(6, 0xc0ac29b7c97c50dd)
DEFINE_TARGET(7, 0x3f84d5b5b5470917)
DEFINE_TARGET(8, 0x9216d5d98979fb1b)
DEFINE_TARGET(9, 0xd1310ba698dfb5ac)
DEFINE_TARGET(10, 0x2ffd72dbd01adfb7)
DEFINE_TARGET(11, 0xb8e1afed6a267e96)
DEFINE_TARGET(12, 0xba7c9045f12c7f99)
DEFINE_TARGET(13, 0x24a19947b3916cf7)
DEFINE_TARGET(14, 0x0801f2e2858efc16)
DEFINE_TARGET(15, 0x636920d871574e69)

static bench_fn const g_targets[] = {
    target_0, target_1, target_2, target_3,
    target_4, target_5, target_6, target_7,
    target_8, target_9, target_10, target_11,
    target_12, target_13, target_14, target_15,
};

static NOINLINE uint64_t bench_indirect(uint64_t iterations) {
    uint64_t value = 1;
    uint32_t state = 0x12345678U;
    for (uint64_t i = 0; i < iterations; ++i) {
        state = state * 1664525U + 1013904223U;
        value = g_targets[(state >> 16) & 15](value + i);
    }
    g_sink = value;
    return value;
}

static NOINLINE uint64_t bench_branch(uint64_t iterations) {
    uint64_t value = 0x123456789abcdef0ULL;
    uint32_t state = 1;
    for (uint64_t i = 0; i < iterations; ++i) {
        state = state * 1664525U + 1013904223U;
        if (state & 0x80000000U) {
            value = _rotl64(value + i, 7) ^ 0x9e3779b97f4a7c15ULL;
        } else {
            value = _rotr64(value ^ i, 11) + 0xd1b54a32d192ed03ULL;
        }
    }
    g_sink = value;
    return value;
}

static NOINLINE uint64_t call_leaf(uint64_t value, uint64_t salt) {
    return _rotl64(value + salt, 9) ^ 0xa0761d6478bd642fULL;
}

static NOINLINE uint64_t call_level_3(uint64_t value) {
    return call_leaf(value, 3) + call_leaf(value, 7);
}

static NOINLINE uint64_t call_level_2(uint64_t value) {
    return call_level_3(value) ^ call_leaf(value, 11);
}

static NOINLINE uint64_t call_level_1(uint64_t value) {
    return call_level_2(value) + call_level_3(value ^ 13);
}

static NOINLINE uint64_t bench_callret(uint64_t iterations) {
    uint64_t value = 1;
    for (uint64_t i = 0; i < iterations; ++i) {
        value = call_level_1(value + i);
    }
    g_sink = value;
    return value;
}

static NOINLINE uint64_t bench_memory(uint64_t iterations) {
    const size_t count = 4 * 1024 * 1024;
    static uint64_t *data;
    if (!data) {
        data = VirtualAlloc(NULL, count * sizeof(*data), MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
        if (!data) {
            return UINT64_MAX;
        }
        for (size_t i = 0; i < count; ++i) {
            data[i] = i * 0x9e3779b97f4a7c15ULL;
        }
    }
    uint64_t value = 0;
    uint32_t state = 1;
    for (uint64_t i = 0; i < iterations; ++i) {
        state = state * 1664525U + 1013904223U;
        size_t index = state & (count - 1);
        value += data[index];
        data[index] ^= value + i;
    }
    g_sink = value;
    return value;
}

// 256-bit work for engines that report AVX2; games pick AVX2 kernels from
// CPUID, so a slow AVX path costs them even when SSE2 code is fast. The
// functions alone are built for AVX2 so the rest of the image stays SSE2.
__attribute__((target("avx2"))) static NOINLINE uint64_t bench_avx2_int(uint64_t iterations) {
    __m256i a = _mm256_set_epi32(1, 2, 3, 4, 5, 6, 7, 8);
    __m256i b = _mm256_set_epi32(9, 10, 11, 12, 13, 14, 15, 16);
    for (uint64_t i = 0; i < iterations; ++i) {
        a = _mm256_add_epi32(a, b);
        b = _mm256_xor_si256(_mm256_slli_epi32(b, 3), a);
        a = _mm256_add_epi64(a, _mm256_set1_epi64x((long long)i));
    }
    uint64_t result[4];
    _mm256_storeu_si256((__m256i *)result, _mm256_xor_si256(a, b));
    g_sink = result[0] ^ result[1] ^ result[2] ^ result[3];
    return g_sink;
}

__attribute__((target("avx2,fma"))) static NOINLINE uint64_t bench_avx_fma(uint64_t iterations) {
    __m256 a = _mm256_set1_ps(1.0001f);
    __m256 b = _mm256_set1_ps(0.9999f);
    __m256 c = _mm256_set1_ps(0.5f);
    for (uint64_t i = 0; i < iterations; ++i) {
        a = _mm256_fmadd_ps(a, b, c);
        c = _mm256_mul_ps(c, b);
    }
    float result[8];
    _mm256_storeu_ps(result, _mm256_add_ps(a, c));
    uint32_t bits;
    memcpy(&bits, &result[0], sizeof(bits));
    g_sink = bits;
    return bits;
}

static int engine_has_avx2(void) {
    int leaf1[4];
    int leaf7[4];
    __cpuid(leaf1, 1);
    __cpuidex(leaf7, 7, 0);
    const int osxsave_avx = (1 << 27) | (1 << 28);
    return (leaf1[2] & osxsave_avx) == osxsave_avx && (leaf7[1] & (1 << 5)) &&
           (leaf1[2] & (1 << 12));
}

static NOINLINE uint64_t bench_vector(uint64_t iterations) {
    __m128i a = _mm_set_epi32(1, 2, 3, 4);
    __m128i b = _mm_set_epi32(5, 6, 7, 8);
    for (uint64_t i = 0; i < iterations; ++i) {
        a = _mm_add_epi32(a, b);
        b = _mm_xor_si128(_mm_slli_epi32(b, 3), a);
        a = _mm_add_epi64(a, _mm_set1_epi64x((long long)i));
    }
    uint64_t result[2];
    _mm_storeu_si128((__m128i *)result, _mm_xor_si128(a, b));
    g_sink = result[0] ^ result[1];
    return result[0] ^ result[1];
}

static NOINLINE uint64_t bench_string(uint64_t iterations) {
    static uint8_t *source;
    static uint8_t *destination;
    const size_t size = 64 * 1024;
    if (!source) {
        source = VirtualAlloc(NULL, size, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
        destination = VirtualAlloc(NULL, size, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
        if (!source || !destination) {
            return UINT64_MAX;
        }
        for (size_t i = 0; i < size; ++i) {
            source[i] = (uint8_t)i;
        }
    }
    uint64_t value = 0;
    for (uint64_t i = 0; i < iterations; ++i) {
        memcpy(destination, source, size);
        value += destination[(i * 4099) & (size - 1)];
        source[i & (size - 1)] ^= (uint8_t)i;
    }
    g_sink = value;
    return value;
}

static volatile LONG64 g_atomic;

static NOINLINE uint64_t bench_atomic(uint64_t iterations) {
    uint64_t value = 0;
    for (uint64_t i = 0; i < iterations; ++i) {
        value += (uint64_t)InterlockedExchangeAdd64(&g_atomic, 1);
    }
    g_sink = value;
    return value;
}

typedef struct WorkerArgs {
    uint64_t iterations;
    uint64_t seed;
    uint64_t result;
} WorkerArgs;

static DWORD WINAPI thread_worker(void *opaque) {
    WorkerArgs *args = opaque;
    uint64_t value = args->seed;
    for (uint64_t i = 0; i < args->iterations; ++i) {
        value = _rotl64(value + i, 13) ^ 0xe7037ed1a0b428dbULL;
        InterlockedExchangeAdd64(&g_atomic, 1);
    }
    args->result = value;
    return 0;
}

static NOINLINE uint64_t bench_threads(uint64_t iterations) {
    HANDLE *handles = calloc(g_threads, sizeof(*handles));
    WorkerArgs *args = calloc(g_threads, sizeof(*args));
    if (!handles || !args) {
        free(handles);
        free(args);
        return UINT64_MAX;
    }
    uint64_t each = (iterations + g_threads - 1) / g_threads;
    for (unsigned i = 0; i < g_threads; ++i) {
        args[i].iterations = each;
        args[i].seed = i + 1;
        handles[i] = CreateThread(NULL, 0, thread_worker, &args[i], 0, NULL);
        if (!handles[i]) {
            ExitProcess(3);
        }
    }
    WaitForMultipleObjects(g_threads, handles, TRUE, INFINITE);
    uint64_t value = 0;
    for (unsigned i = 0; i < g_threads; ++i) {
        CloseHandle(handles[i]);
        value ^= args[i].result;
    }
    free(handles);
    free(args);
    g_sink = value;
    return value;
}

static NOINLINE uint64_t bench_tsc(uint64_t iterations) {
    uint64_t value = 0;
    for (uint64_t i = 0; i < iterations; ++i) {
        value ^= __rdtsc() + i;
    }
    g_sink = value;
    return value;
}

static NOINLINE uint64_t bench_cpuid(uint64_t iterations) {
    int regs[4];
    uint64_t value = 0;
    for (uint64_t i = 0; i < iterations; ++i) {
        __cpuidex(regs, 7, (int)(i & 1));
        value += (uint32_t)regs[i & 3];
    }
    g_sink = value;
    return value;
}

static NOINLINE uint64_t bench_winapi(uint64_t iterations) {
    LARGE_INTEGER counter;
    uint64_t value = 0;
    for (uint64_t i = 0; i < iterations; ++i) {
        QueryPerformanceCounter(&counter);
        value ^= (uint64_t)counter.QuadPart + GetCurrentThreadId() + i;
    }
    g_sink = value;
    return value;
}

static NOINLINE uint64_t bench_winapi_qpc(uint64_t iterations) {
    LARGE_INTEGER counter;
    uint64_t value = 0;
    for (uint64_t i = 0; i < iterations; ++i) {
        QueryPerformanceCounter(&counter);
        value ^= (uint64_t)counter.QuadPart + i;
    }
    g_sink = value;
    return value;
}

static NOINLINE uint64_t bench_winapi_threadid(uint64_t iterations) {
    uint64_t value = 0;
    for (uint64_t i = 0; i < iterations; ++i) {
        value ^= (uint64_t)GetCurrentThreadId() + i;
    }
    g_sink = value;
    return value;
}

static NOINLINE uint64_t bench_native_leaf(uint64_t iterations) {
    uint64_t value = g_sink;
    for (uint64_t i = 0; i < iterations; ++i) {
        value = g_native_leaf(value ^ i);
    }
    g_sink = value;
    return value;
}

// A native target that is not a pure integer leaf, so every call leaves
// through the full native exit.
static NOINLINE uint64_t bench_native_exit_call(uint64_t iterations) {
    uint64_t value = g_sink;
    for (uint64_t i = 0; i < iterations; ++i) {
        value = g_native_exit(value ^ i);
    }
    g_sink = value;
    return value;
}

// Calls through import stubs (`call stub` then `jmp [target]`), the shape of
// import calls in many shipped games: the native transfer is an indirect
// jump, and the return comes back to the call site of the stub.
static NOINLINE uint64_t bench_native_stub_leaf_call(uint64_t iterations) {
    uint64_t value = g_sink;
    for (uint64_t i = 0; i < iterations; ++i) {
        value = bench_native_stub_leaf(value ^ i);
    }
    g_sink = value;
    return value;
}

static NOINLINE uint64_t bench_native_stub_exit_call(uint64_t iterations) {
    uint64_t value = g_sink;
    for (uint64_t i = 0; i < iterations; ++i) {
        value = bench_native_stub_exit(value ^ i);
    }
    g_sink = value;
    return value;
}

static NOINLINE uint64_t bench_native_indirect(uint64_t iterations) {
    native_leaf_fn targets[] = {g_native_leaf, g_native_leaf_alt};
    uint64_t value = g_sink;
    for (uint64_t i = 0; i < iterations; ++i) {
        value = targets[i & 1](value ^ i);
    }
    g_sink = value;
    return value;
}

#define MXCSR_STATUS_MASK 0x003fU
#define MXCSR_CONTROL_MASK 0xffc0U

static NOINLINE uint64_t bench_native_fp_control(uint64_t iterations) {
    uint32_t original = _mm_getcsr();
    uint64_t value = g_sink;
    for (uint64_t i = 0; i < iterations; ++i) {
        uint32_t desired = (original | 0x1f80U) & ~0x6000U;
        desired |= (uint32_t)(i & 3) << 13;
        _mm_setcsr(desired);
        value = g_native_leaf(value ^ i);
        value ^= (uint64_t)((_mm_getcsr() ^ desired) & MXCSR_CONTROL_MASK) << 32;
    }
    _mm_setcsr(original);
    g_sink = value;
    return value;
}

static NOINLINE uint64_t bench_native_fp_status(uint64_t iterations) {
    uint32_t original = _mm_getcsr();
    uint64_t value = g_sink;
    for (uint64_t i = 0; i < iterations; ++i) {
        uint32_t desired = (original & ~MXCSR_STATUS_MASK) | (uint32_t)(i & MXCSR_STATUS_MASK);
        _mm_setcsr(desired);
        value = g_native_leaf(value ^ i);
        value ^= (uint64_t)(_mm_getcsr() & MXCSR_STATUS_MASK) << 48;
    }
    _mm_setcsr(original);
    g_sink = value;
    return value;
}

static DWORD WINAPI native_thread_worker(void *opaque) {
    WorkerArgs *args = opaque;
    uint64_t value = args->seed;
    for (uint64_t i = 0; i < args->iterations; ++i) {
        value = g_native_leaf(value ^ i);
    }
    args->result = value;
    return 0;
}

static NOINLINE uint64_t bench_native_threaded(uint64_t iterations) {
    HANDLE *handles = calloc(g_threads, sizeof(*handles));
    WorkerArgs *args = calloc(g_threads, sizeof(*args));
    if (!handles || !args) {
        free(handles);
        free(args);
        return UINT64_MAX;
    }
    uint64_t each = (iterations + g_threads - 1) / g_threads;
    for (unsigned i = 0; i < g_threads; ++i) {
        args[i].iterations = each;
        args[i].seed = i + 1;
        handles[i] = CreateThread(NULL, 0, native_thread_worker, &args[i], 0, NULL);
        if (!handles[i]) {
            ExitProcess(3);
        }
    }
    WaitForMultipleObjects(g_threads, handles, TRUE, INFINITE);
    uint64_t value = 0;
    for (unsigned i = 0; i < g_threads; ++i) {
        CloseHandle(handles[i]);
        value ^= args[i].result;
    }
    free(handles);
    free(args);
    g_sink = value;
    return value;
}

static NOINLINE uint64_t bench_native_args(uint64_t iterations) {
    uint64_t value = g_sink;
    for (uint64_t i = 0; i < iterations; ++i) {
        value = g_native_args(value, i, value + 2, i + 3,
                              value + 4, i + 5, value + 6, i + 7);
    }
    g_sink = value;
    return value;
}

static NOINLINE uint64_t bench_native_callback_target(uint64_t value) {
    return value * 0xbf58476d1ce4e5b9ULL;
}

static NOINLINE uint64_t bench_native_roundtrip(uint64_t iterations) {
    uint64_t value = g_sink;
    for (uint64_t i = 0; i < iterations; ++i) {
        value = g_native_roundtrip(bench_native_callback_target, value ^ i);
    }
    g_sink = value;
    return value;
}

static NOINLINE uint64_t bench_native_callback_loop(uint64_t iterations) {
    uint64_t value = g_native_callback_loop(
        bench_native_callback_target, g_sink, iterations
    );
    g_sink = value;
    return value;
}

static HANDLE create_temp_data_file(void) {
    wchar_t directory[MAX_PATH];
    wchar_t path[MAX_PATH];
    if (!GetTempPathW(MAX_PATH, directory) || !GetTempFileNameW(directory, L"c8b", 0, path)) {
        return INVALID_HANDLE_VALUE;
    }
    HANDLE file = CreateFileW(path, GENERIC_READ | GENERIC_WRITE, 0, NULL, CREATE_ALWAYS,
                              FILE_ATTRIBUTE_TEMPORARY | FILE_FLAG_DELETE_ON_CLOSE, NULL);
    if (file == INVALID_HANDLE_VALUE) {
        return file;
    }
    uint8_t data[64 * 1024];
    for (size_t i = 0; i < sizeof(data); ++i) {
        data[i] = (uint8_t)i;
    }
    DWORD written = 0;
    if (!WriteFile(file, data, sizeof(data), &written, NULL) || written != sizeof(data)) {
        CloseHandle(file);
        return INVALID_HANDLE_VALUE;
    }
    return file;
}

static NOINLINE uint64_t bench_readfile(uint64_t iterations) {
    static HANDLE file = INVALID_HANDLE_VALUE;
    static uint8_t *data;
    if (file == INVALID_HANDLE_VALUE) {
        file = create_temp_data_file();
    }
    if (!data) {
        data = VirtualAlloc(NULL, 64 * 1024, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
    }
    if (file == INVALID_HANDLE_VALUE || !data) {
        return UINT64_MAX;
    }
    uint64_t value = 0;
    LARGE_INTEGER zero = {0};
    for (uint64_t i = 0; i < iterations; ++i) {
        DWORD read = 0;
        SetFilePointerEx(file, zero, NULL, FILE_BEGIN);
        if (!ReadFile(file, data, 64 * 1024, &read, NULL)) {
            ExitProcess(4);
        }
        value += data[(i * 4099) & 0xffff] + read;
    }
    g_sink = value;
    return value;
}

static NOINLINE uint64_t bench_protect(uint64_t iterations) {
    static uint8_t *page;
    if (!page) {
        page = VirtualAlloc(NULL, 4096, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
    }
    if (!page) {
        return UINT64_MAX;
    }
    DWORD old_protect;
    uint64_t value = 0;
    for (uint64_t i = 0; i < iterations; ++i) {
        VirtualProtect(page, 4096, PAGE_EXECUTE_READ, &old_protect);
        VirtualProtect(page, 4096, PAGE_READWRITE, &old_protect);
        page[i & 4095] = (uint8_t)i;
        value += page[i & 4095];
    }
    g_sink = value;
    return value;
}

static NOINLINE uint64_t bench_map(uint64_t iterations) {
    static HANDLE mapping;
    if (!mapping) {
        mapping = CreateFileMappingW(INVALID_HANDLE_VALUE, NULL, PAGE_READWRITE, 0, 64 * 1024, NULL);
    }
    if (!mapping) {
        return UINT64_MAX;
    }
    uint64_t value = 0;
    for (uint64_t i = 0; i < iterations; ++i) {
        uint8_t *view = MapViewOfFile(mapping, FILE_MAP_ALL_ACCESS, 0, 0, 64 * 1024);
        if (!view) {
            ExitProcess(5);
        }
        view[0] = (uint8_t)i;
        value += view[0];
        UnmapViewOfFile(view);
    }
    g_sink = value;
    return value;
}

typedef uint32_t (*generated_fn)(void);

static void write_generated_block(uint8_t *code, uint32_t value) {
    code[0] = 0xb8;
    memcpy(code + 1, &value, sizeof(value));
    code[5] = 0xc3;
    memset(code + 6, 0x90, 10);
}

static NOINLINE uint64_t bench_coldcode(uint64_t iterations) {
    if (iterations > (1ULL << 20)) {
        return UINT64_MAX;
    }
    size_t size = (size_t)iterations * 16;
    size = (size + 4095) & ~(size_t)4095;
    uint8_t *code = VirtualAlloc(NULL, size, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
    if (!code) {
        return UINT64_MAX;
    }
    for (uint64_t i = 0; i < iterations; ++i) {
        write_generated_block(code + i * 16, (uint32_t)i);
    }
    DWORD old_protect;
    FlushInstructionCache(GetCurrentProcess(), code, size);
    VirtualProtect(code, size, PAGE_EXECUTE_READ, &old_protect);
    uint64_t value = 0;
    for (uint64_t i = 0; i < iterations; ++i) {
        value += ((generated_fn)(code + i * 16))();
    }
    VirtualFree(code, 0, MEM_RELEASE);
    g_sink = value;
    return value;
}

static generated_fn *wide_targets(void) {
    static generated_fn targets[4096];
    static uint8_t *code;
    if (!code) {
        size_t size = sizeof(targets) / sizeof(targets[0]) * 16;
        code = VirtualAlloc(NULL, size, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
        if (!code) {
            return NULL;
        }
        for (size_t i = 0; i < sizeof(targets) / sizeof(targets[0]); ++i) {
            write_generated_block(code + i * 16, (uint32_t)i);
            targets[i] = (generated_fn)(code + i * 16);
        }
        DWORD old_protect;
        FlushInstructionCache(GetCurrentProcess(), code, size);
        VirtualProtect(code, size, PAGE_EXECUTE_READ, &old_protect);
        for (size_t i = 0; i < sizeof(targets) / sizeof(targets[0]); ++i) {
            g_sink += targets[i]();
        }
    }
    return targets;
}

static NOINLINE uint64_t bench_dispatch_wide(uint64_t iterations) {
    generated_fn *targets = wide_targets();
    if (!targets) {
        return UINT64_MAX;
    }
    uint64_t value = 0;
    uint32_t state = 1;
    for (uint64_t i = 0; i < iterations; ++i) {
        state = state * 1664525U + 1013904223U;
        value += targets[(state >> 8) & 4095]();
    }
    g_sink = value;
    return value;
}

static NOINLINE uint64_t bench_flush_data(uint64_t iterations) {
    static uint8_t *data;
    if (!data) {
        data = VirtualAlloc(NULL, 4096, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
        if (!data) {
            return UINT64_MAX;
        }
    }
    uint64_t value = 0;
    for (uint64_t i = 0; i < iterations; ++i) {
        data[i & 4095] = (uint8_t)i;
        FlushInstructionCache(GetCurrentProcess(), data, 4096);
        value += data[i & 4095];
    }
    g_sink = value;
    return value;
}

static HANDLE create_temp_code_file(void) {
    wchar_t directory[MAX_PATH];
    wchar_t path[MAX_PATH];
    if (!GetTempPathW(MAX_PATH, directory) || !GetTempFileNameW(directory, L"c8c", 0, path)) {
        return INVALID_HANDLE_VALUE;
    }
    HANDLE file = CreateFileW(path, GENERIC_READ | GENERIC_WRITE, 0, NULL, CREATE_ALWAYS,
                              FILE_ATTRIBUTE_TEMPORARY | FILE_FLAG_DELETE_ON_CLOSE, NULL);
    if (file == INVALID_HANDLE_VALUE) {
        return file;
    }
    uint8_t data[64 * 1024];
    memset(data, 0x90, sizeof(data));
    write_generated_block(data, 0x12345678U);
    DWORD written = 0;
    if (!WriteFile(file, data, sizeof(data), &written, NULL) || written != sizeof(data)) {
        CloseHandle(file);
        return INVALID_HANDLE_VALUE;
    }
    return file;
}

static NOINLINE uint64_t bench_readfile_code(uint64_t iterations) {
    static HANDLE file = INVALID_HANDLE_VALUE;
    static uint8_t *code;
    if (file == INVALID_HANDLE_VALUE) {
        file = create_temp_code_file();
    }
    if (!code) {
        code = VirtualAlloc(NULL, 64 * 1024, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
    }
    if (file == INVALID_HANDLE_VALUE || !code) {
        return UINT64_MAX;
    }
    uint64_t value = 0;
    LARGE_INTEGER zero = {0};
    DWORD old_protect;
    for (uint64_t i = 0; i < iterations; ++i) {
        DWORD read = 0;
        VirtualProtect(code, 64 * 1024, PAGE_READWRITE, &old_protect);
        SetFilePointerEx(file, zero, NULL, FILE_BEGIN);
        if (!ReadFile(file, code, 64 * 1024, &read, NULL)) {
            ExitProcess(6);
        }
        FlushInstructionCache(GetCurrentProcess(), code, 6);
        VirtualProtect(code, 64 * 1024, PAGE_EXECUTE_READ, &old_protect);
        value += ((generated_fn)code)() + read + i;
    }
    g_sink = value;
    return value;
}

static NOINLINE uint64_t bench_smc(uint64_t iterations) {
    static uint8_t *code;
    if (!code) {
        code = VirtualAlloc(NULL, 4096, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
    }
    if (!code) {
        return UINT64_MAX;
    }
    uint64_t value = 0;
    DWORD old_protect;
    for (uint64_t i = 0; i < iterations; ++i) {
        VirtualProtect(code, 4096, PAGE_READWRITE, &old_protect);
        write_generated_block(code, (uint32_t)i);
        FlushInstructionCache(GetCurrentProcess(), code, 6);
        VirtualProtect(code, 4096, PAGE_EXECUTE_READ, &old_protect);
        value += ((generated_fn)code)();
    }
    g_sink = value;
    return value;
}

typedef struct Scenario {
    const char *name;
    bench_fn run;
    uint64_t initial_iterations;
} Scenario;

static const Scenario g_scenarios[] = {
    {"noop", bench_noop, 1024},
    {"integer", bench_integer, 1024},
    {"division", bench_division, 1024},
    {"callret", bench_callret, 1024},
    {"indirect", bench_indirect, 1024},
    {"branch", bench_branch, 1024},
    {"memory", bench_memory, 1024},
    {"vector", bench_vector, 1024},
    {"avx2-int", bench_avx2_int, 1024},
    {"avx-fma", bench_avx_fma, 1024},
    {"x87-arithmetic", bench_x87_arithmetic, 1024},
    {"x87-stack", bench_x87_stack, 1024},
    {"x87-transcendental", bench_x87_transcendental, 64},
    {"string", bench_string, 1},
    {"atomic", bench_atomic, 1024},
    {"threads", bench_threads, 1024 * 1024},
    {"tsc", bench_tsc, 1024},
    {"cpuid", bench_cpuid, 64},
    {"winapi", bench_winapi, 64},
    {"winapi-qpc", bench_winapi_qpc, 64},
    {"winapi-threadid", bench_winapi_threadid, 64},
    {"native-leaf", bench_native_leaf, 64},
    {"native-indirect", bench_native_indirect, 64},
    {"native-exit", bench_native_exit_call, 64},
    {"native-stub-leaf", bench_native_stub_leaf_call, 64},
    {"native-stub-exit", bench_native_stub_exit_call, 64},
    {"native-fp-control", bench_native_fp_control, 64},
    {"native-fp-status", bench_native_fp_status, 64},
    {"native-threaded", bench_native_threaded, 1024 * 1024},
    {"native-args", bench_native_args, 64},
    {"native-roundtrip", bench_native_roundtrip, 64},
    {"native-callback-loop", bench_native_callback_loop, 64},
    {"coldcode", bench_coldcode, 16},
    {"dispatch-wide", bench_dispatch_wide, 1024},
    {"readfile", bench_readfile, 1},
    {"readfile-code", bench_readfile_code, 1},
    {"flush-data", bench_flush_data, 1},
    {"protect", bench_protect, 1},
    {"map", bench_map, 1},
    {"smc", bench_smc, 1},
};

static const Scenario *find_scenario(const char *name) {
    for (size_t i = 0; i < sizeof(g_scenarios) / sizeof(g_scenarios[0]); ++i) {
        if (strcmp(name, g_scenarios[i].name) == 0) {
            return &g_scenarios[i];
        }
    }
    return NULL;
}

static void usage(const char *program) {
    fprintf(stderr, "usage: %s --scenario NAME [--duration-ms N] [--iterations N] [--engine NAME] [--threads N] [--output FILE]\n"
                    "       %s --features [--engine NAME] [--output FILE]\n", program, program);
    fprintf(stderr, "scenarios:");
    for (size_t i = 0; i < sizeof(g_scenarios) / sizeof(g_scenarios[0]); ++i) {
        fprintf(stderr, " %s", g_scenarios[i].name);
    }
    fprintf(stderr, "\n");
}

int main(int argc, char **argv) {
    const char *scenario_name = NULL;
    uint64_t requested_iterations = 0;
    uint64_t duration_ms = 1000;
    const char *output_path = NULL;
    int features = 0;
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--scenario") == 0 && i + 1 < argc) {
            scenario_name = argv[++i];
        } else if (strcmp(argv[i], "--duration-ms") == 0 && i + 1 < argc) {
            duration_ms = _strtoui64(argv[++i], NULL, 10);
        } else if (strcmp(argv[i], "--iterations") == 0 && i + 1 < argc) {
            requested_iterations = _strtoui64(argv[++i], NULL, 10);
        } else if (strcmp(argv[i], "--engine") == 0 && i + 1 < argc) {
            g_engine = argv[++i];
        } else if (strcmp(argv[i], "--threads") == 0 && i + 1 < argc) {
            g_threads = (unsigned)strtoul(argv[++i], NULL, 10);
        } else if (strcmp(argv[i], "--output") == 0 && i + 1 < argc) {
            output_path = argv[++i];
        } else if (strcmp(argv[i], "--features") == 0) {
            features = 1;
        } else {
            usage(argv[0]);
            return 2;
        }
    }
    if (features) {
        // The CPUID image the engine shows guests decides which code paths
        // (SSE2, AVX, AVX2, ...) a program runs.
        int leaf1[4];
        int leaf7[4];
        __cpuid(leaf1, 1);
        __cpuidex(leaf7, 7, 0);
        FILE *output = output_path ? fopen(output_path, "a") : stdout;
        if (!output) {
            return 4;
        }
        fprintf(output, "{\"schema\":1,\"engine\":\"%s\",\"features\":true,"
                "\"cpuid1_ecx\":\"%08x\",\"cpuid1_edx\":\"%08x\","
                "\"cpuid7_ebx\":\"%08x\",\"cpuid7_ecx\":\"%08x\",\"avx2\":%d}\n",
                g_engine, (unsigned)leaf1[2], (unsigned)leaf1[3], (unsigned)leaf7[1],
                (unsigned)leaf7[2], engine_has_avx2());
        if (output != stdout) {
            fclose(output);
        }
        return 0;
    }
    const Scenario *scenario = find_scenario(scenario_name ? scenario_name : "");
    if (!scenario || g_threads == 0 || g_threads > MAXIMUM_WAIT_OBJECTS) {
        usage(argv[0]);
        return 2;
    }
    if (strncmp(scenario->name, "avx", 3) == 0 && !engine_has_avx2()) {
        fprintf(stderr, "%s needs AVX2 and FMA, which this engine does not report\n", scenario->name);
        return 5;
    }
    if (strncmp(scenario->name, "native-", 7) == 0 && !load_native_helper()) {
        fprintf(stderr, "failed to load translator-bench-native.dll: %lu\n", GetLastError());
        return 3;
    }

    LARGE_INTEGER frequency;
    QueryPerformanceFrequency(&frequency);
    uint64_t iterations = requested_iterations ? requested_iterations : scenario->initial_iterations;
    if (!requested_iterations) {
        // Do not let first-touch setup or initial translation choose the measured workload.
        scenario->run(scenario->initial_iterations);
        for (;;) {
            LARGE_INTEGER begin;
            LARGE_INTEGER end;
            QueryPerformanceCounter(&begin);
            scenario->run(iterations);
            QueryPerformanceCounter(&end);
            uint64_t elapsed_ns = qpc_ns((LARGE_INTEGER){.QuadPart = end.QuadPart - begin.QuadPart}, frequency);
            if (elapsed_ns >= duration_ms * 1000000ULL || iterations > UINT64_MAX / 2) {
                break;
            }
            iterations *= 2;
        }
    }

    FILETIME create_time;
    FILETIME exit_time;
    FILETIME kernel_before;
    FILETIME user_before;
    FILETIME kernel_after;
    FILETIME user_after;
    GetProcessTimes(GetCurrentProcess(), &create_time, &exit_time, &kernel_before, &user_before);
    LARGE_INTEGER begin;
    LARGE_INTEGER end;
    QueryPerformanceCounter(&begin);
    uint64_t checksum = scenario->run(iterations);
    QueryPerformanceCounter(&end);
    GetProcessTimes(GetCurrentProcess(), &create_time, &exit_time, &kernel_after, &user_after);

    LARGE_INTEGER elapsed = {.QuadPart = end.QuadPart - begin.QuadPart};
    uint64_t elapsed_ns = qpc_ns(elapsed, frequency);
    uint64_t cpu_100ns = filetime_100ns(kernel_after) + filetime_100ns(user_after)
                       - filetime_100ns(kernel_before) - filetime_100ns(user_before);
    double ns_per_op = iterations ? (double)elapsed_ns / (double)iterations : 0.0;
    // Append to a file when asked: some Wine builds do not pass a console
    // program's stdout through to a redirected Unix descriptor.
    FILE *output = stdout;
    if (output_path && !(output = fopen(output_path, "a"))) {
        fprintf(stderr, "cannot open %s\n", output_path);
        return 4;
    }
    fprintf(output, "{\"schema\":1,\"engine\":\"%s\",\"scenario\":\"%s\",\"threads\":%u,"
           "\"iterations\":%llu,\"elapsed_ns\":%llu,\"cpu_100ns\":%llu,"
           "\"ns_per_op\":%.3f,\"checksum\":\"%016llx\"}\n",
           g_engine, scenario->name, g_threads,
           (unsigned long long)iterations, (unsigned long long)elapsed_ns,
           (unsigned long long)cpu_100ns, ns_per_op, (unsigned long long)checksum);
    if (output != stdout) {
        fclose(output);
    }
    return checksum == UINT64_MAX ? 1 : 0;
}
