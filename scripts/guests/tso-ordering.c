#define _GNU_SOURCE

#include <pthread.h>
#include <sched.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/*
 * Each array slot is an independent litmus execution. Threads walk the arrays
 * together, producing millions of observations without a pthread barrier per
 * execution. MP, IRIW, WRC, and 2+2W outcomes are forbidden by x86 TSO. RWC
 * and SB are observation-only because x86 permits their StoreLoad outcomes.
 */

enum {
    ACTOR_COUNT = 4,
    DEFAULT_SLOTS = 2000000,
    MAX_RELAXED_ATTEMPTS = 8,
};

typedef struct State State;
typedef void (*Actor)(State *);

typedef enum {
    IRIW,
    MP,
    WRC,
    RWC,
    TWO_PLUS_TWO,
    SB,
} Outcome;

typedef enum {
    RELAXED_REQUIRED,
    RELAXED_OPTIONAL,
    CONTROL,
    TSO_ALLOWED,
} Strength;

typedef struct {
    const char *name;
    Actor actors[ACTOR_COUNT];
    unsigned actor_count;
    Outcome outcome;
    Strength strength;
    size_t stride;
    size_t offset;
} TestCase;

typedef struct {
    State *state;
    Actor actor;
    unsigned id;
} Worker;

struct State {
    uint8_t *x;
    uint8_t *y;
    uint64_t *result[ACTOR_COUNT];
    volatile uint32_t *gate;
    size_t slots;
    size_t stride;
    size_t offset;
    int prime;
    int cpus[ACTOR_COUNT];
    pthread_barrier_t start;
};

typedef uint32_t Vec4u32 __attribute__((vector_size(16)));
typedef uint32_t Vec8u32 __attribute__((vector_size(32)));

static inline __attribute__((always_inline)) void *slot(
    uint8_t *base,
    const State *state,
    size_t index)
{
    return base + index * state->stride + state->offset;
}

static inline __attribute__((always_inline)) void gate_wait(
    const State *state,
    unsigned actor,
    size_t index)
{
    volatile uint32_t *gate = &state->gate[index];
    if ((index & (ACTOR_COUNT - 1)) == actor) {
        __atomic_store_n(gate, 1, __ATOMIC_RELAXED);
        return;
    }
    while (__atomic_load_n(gate, __ATOMIC_RELAXED) == 0)
        __asm__ volatile("pause");
}

static inline __attribute__((always_inline)) void gate_wait2(
    const State *state,
    unsigned actor,
    size_t index)
{
    volatile uint32_t *gate = &state->gate[index];
    if ((index & 1) == actor) {
        __atomic_store_n(gate, 1, __ATOMIC_RELAXED);
        return;
    }
    while (__atomic_load_n(gate, __ATOMIC_RELAXED) == 0)
        __asm__ volatile("pause");
}

static inline __attribute__((always_inline)) void gate_wait3(
    const State *state,
    unsigned actor,
    size_t index)
{
    volatile uint32_t *gate = &state->gate[index];
    if (index % 3 == actor) {
        __atomic_store_n(gate, 1, __ATOMIC_RELAXED);
        return;
    }
    while (__atomic_load_n(gate, __ATOMIC_RELAXED) == 0)
        __asm__ volatile("pause");
}

#define DEFINE_IRIW_SCALAR(name, type, store, load)                            \
    static void name##_p0(State *state)                                        \
    {                                                                           \
        for (size_t i = state->slots; i-- > 0;) {                              \
            gate_wait(state, 0, i);                                             \
            __asm__ volatile(store " $1, (%0)"                                 \
                             :                                                  \
                             : "r"(slot(state->x, state, i))                    \
                             : "memory");                                       \
        }                                                                       \
    }                                                                           \
                                                                                \
    static void name##_p1(State *state)                                        \
    {                                                                           \
        for (size_t i = state->slots; i-- > 0;) {                              \
            type x;                                                             \
            type y;                                                             \
            gate_wait(state, 1, i);                                             \
            __asm__ volatile(load " (%2), %0\n\t" load " (%3), %1"            \
                             : "=&r"(x), "=&r"(y)                              \
                             : "r"(slot(state->x, state, i)),                   \
                               "r"(slot(state->y, state, i))                    \
                             : "memory");                                       \
            state->result[0][i] = x;                                            \
            state->result[1][i] = y;                                            \
        }                                                                       \
    }                                                                           \
                                                                                \
    static void name##_p2(State *state)                                        \
    {                                                                           \
        for (size_t i = state->slots; i-- > 0;) {                              \
            gate_wait(state, 2, i);                                             \
            __asm__ volatile(store " $1, (%0)"                                 \
                             :                                                  \
                             : "r"(slot(state->y, state, i))                    \
                             : "memory");                                       \
        }                                                                       \
    }                                                                           \
                                                                                \
    static void name##_p3(State *state)                                        \
    {                                                                           \
        for (size_t i = state->slots; i-- > 0;) {                              \
            type y;                                                             \
            type x;                                                             \
            gate_wait(state, 3, i);                                             \
            __asm__ volatile(load " (%2), %0\n\t" load " (%3), %1"            \
                             : "=&r"(y), "=&r"(x)                              \
                             : "r"(slot(state->y, state, i)),                   \
                               "r"(slot(state->x, state, i))                    \
                             : "memory");                                       \
            state->result[2][i] = y;                                            \
            state->result[3][i] = x;                                            \
        }                                                                       \
    }

DEFINE_IRIW_SCALAR(iriw8, uint32_t, "movb", "movzbl")
DEFINE_IRIW_SCALAR(iriw16, uint32_t, "movw", "movzwl")
DEFINE_IRIW_SCALAR(iriw32, uint32_t, "movl", "movl")
DEFINE_IRIW_SCALAR(iriw64, uint64_t, "movq", "movq")

static void iriw_disp_p0(State *state)
{
    for (size_t i = state->slots; i-- > 0;) {
        gate_wait(state, 0, i);
        __asm__ volatile("movl $1, 1(%0)"
                         :
                         : "r"(slot(state->x, state, i))
                         : "memory");
    }
}

static void iriw_disp_p1(State *state)
{
    for (size_t i = state->slots; i-- > 0;) {
        uint32_t x;
        uint32_t y;
        gate_wait(state, 1, i);
        __asm__ volatile(
            "movl 1(%2), %0\n\t"
            "movl 1(%3), %1"
            : "=&r"(x), "=&r"(y)
            : "r"(slot(state->x, state, i)),
              "r"(slot(state->y, state, i))
            : "memory");
        state->result[0][i] = x;
        state->result[1][i] = y;
    }
}

static void iriw_disp_p2(State *state)
{
    for (size_t i = state->slots; i-- > 0;) {
        gate_wait(state, 2, i);
        __asm__ volatile("movl $1, 1(%0)"
                         :
                         : "r"(slot(state->y, state, i))
                         : "memory");
    }
}

static void iriw_disp_p3(State *state)
{
    for (size_t i = state->slots; i-- > 0;) {
        uint32_t y;
        uint32_t x;
        gate_wait(state, 3, i);
        __asm__ volatile(
            "movl 1(%2), %0\n\t"
            "movl 1(%3), %1"
            : "=&r"(y), "=&r"(x)
            : "r"(slot(state->y, state, i)),
              "r"(slot(state->x, state, i))
            : "memory");
        state->result[2][i] = y;
        state->result[3][i] = x;
    }
}

static void iriw_index_p0(State *state)
{
    for (size_t i = state->slots; i-- > 0;) {
        gate_wait(state, 0, i);
        __asm__ volatile("movl $1, (%0,%1,4)"
                         :
                         : "r"(state->x), "r"(i)
                         : "memory");
    }
}

static void iriw_index_p1(State *state)
{
    for (size_t i = state->slots; i-- > 0;) {
        uint32_t x;
        uint32_t y;
        gate_wait(state, 1, i);
        __asm__ volatile(
            "movl (%2,%4,4), %0\n\t"
            "movl (%3,%4,4), %1"
            : "=&r"(x), "=&r"(y)
            : "r"(state->x), "r"(state->y), "r"(i)
            : "memory");
        state->result[0][i] = x;
        state->result[1][i] = y;
    }
}

static void iriw_index_p2(State *state)
{
    for (size_t i = state->slots; i-- > 0;) {
        gate_wait(state, 2, i);
        __asm__ volatile("movl $1, (%0,%1,4)"
                         :
                         : "r"(state->y), "r"(i)
                         : "memory");
    }
}

static void iriw_index_p3(State *state)
{
    for (size_t i = state->slots; i-- > 0;) {
        uint32_t y;
        uint32_t x;
        gate_wait(state, 3, i);
        __asm__ volatile(
            "movl (%2,%4,4), %0\n\t"
            "movl (%3,%4,4), %1"
            : "=&r"(y), "=&r"(x)
            : "r"(state->y), "r"(state->x), "r"(i)
            : "memory");
        state->result[2][i] = y;
        state->result[3][i] = x;
    }
}

static void iriw_lfence_p1(State *state)
{
    for (size_t i = state->slots; i-- > 0;) {
        uint32_t x;
        uint32_t y;
        gate_wait(state, 1, i);
        __asm__ volatile(
            "movl (%2), %0\n\t"
            "lfence\n\t"
            "movl (%3), %1"
            : "=&r"(x), "=&r"(y)
            : "r"(slot(state->x, state, i)),
              "r"(slot(state->y, state, i))
            : "memory");
        state->result[0][i] = x;
        state->result[1][i] = y;
    }
}

static void iriw_lfence_p3(State *state)
{
    for (size_t i = state->slots; i-- > 0;) {
        uint32_t y;
        uint32_t x;
        gate_wait(state, 3, i);
        __asm__ volatile(
            "movl (%2), %0\n\t"
            "lfence\n\t"
            "movl (%3), %1"
            : "=&r"(y), "=&r"(x)
            : "r"(slot(state->y, state, i)),
              "r"(slot(state->x, state, i))
            : "memory");
        state->result[2][i] = y;
        state->result[3][i] = x;
    }
}

static void iriw_mfence_p1(State *state)
{
    for (size_t i = state->slots; i-- > 0;) {
        uint32_t x;
        uint32_t y;
        gate_wait(state, 1, i);
        __asm__ volatile(
            "movl (%2), %0\n\t"
            "mfence\n\t"
            "movl (%3), %1"
            : "=&r"(x), "=&r"(y)
            : "r"(slot(state->x, state, i)),
              "r"(slot(state->y, state, i))
            : "memory");
        state->result[0][i] = x;
        state->result[1][i] = y;
    }
}

static void iriw_mfence_p3(State *state)
{
    for (size_t i = state->slots; i-- > 0;) {
        uint32_t y;
        uint32_t x;
        gate_wait(state, 3, i);
        __asm__ volatile(
            "movl (%2), %0\n\t"
            "mfence\n\t"
            "movl (%3), %1"
            : "=&r"(y), "=&r"(x)
            : "r"(slot(state->y, state, i)),
              "r"(slot(state->x, state, i))
            : "memory");
        state->result[2][i] = y;
        state->result[3][i] = x;
    }
}

static inline __attribute__((always_inline)) void keep_vector_state(void)
{
}

static inline __attribute__((always_inline)) void clear_ymm_state(void)
{
    __asm__ volatile("vzeroupper" : : : "memory");
}

#define DEFINE_IRIW_VECTOR(name, type, move, ones, cleanup)                    \
    static void name##_p0(State *state)                                        \
    {                                                                           \
        type one = ones;                                                        \
        for (size_t i = state->slots; i-- > 0;) {                              \
            gate_wait(state, 0, i);                                             \
            __asm__ volatile(move " %1, (%0)"                                  \
                             :                                                  \
                             : "r"(slot(state->x, state, i)), "x"(one)          \
                             : "memory");                                       \
        }                                                                       \
        cleanup();                                                              \
    }                                                                           \
                                                                                \
    static void name##_p1(State *state)                                        \
    {                                                                           \
        for (size_t i = state->slots; i-- > 0;) {                              \
            type x;                                                             \
            type y;                                                             \
            gate_wait(state, 1, i);                                             \
            __asm__ volatile(move " (%2), %0\n\t" move " (%3), %1"            \
                             : "=&x"(x), "=&x"(y)                              \
                             : "r"(slot(state->x, state, i)),                   \
                               "r"(slot(state->y, state, i))                    \
                             : "memory");                                       \
            state->result[0][i] = x[0];                                         \
            state->result[1][i] = y[0];                                         \
        }                                                                       \
        cleanup();                                                              \
    }                                                                           \
                                                                                \
    static void name##_p2(State *state)                                        \
    {                                                                           \
        type one = ones;                                                        \
        for (size_t i = state->slots; i-- > 0;) {                              \
            gate_wait(state, 2, i);                                             \
            __asm__ volatile(move " %1, (%0)"                                  \
                             :                                                  \
                             : "r"(slot(state->y, state, i)), "x"(one)          \
                             : "memory");                                       \
        }                                                                       \
        cleanup();                                                              \
    }                                                                           \
                                                                                \
    static void name##_p3(State *state)                                        \
    {                                                                           \
        for (size_t i = state->slots; i-- > 0;) {                              \
            type y;                                                             \
            type x;                                                             \
            gate_wait(state, 3, i);                                             \
            __asm__ volatile(move " (%2), %0\n\t" move " (%3), %1"            \
                             : "=&x"(y), "=&x"(x)                              \
                             : "r"(slot(state->y, state, i)),                   \
                               "r"(slot(state->x, state, i))                    \
                             : "memory");                                       \
            state->result[2][i] = y[0];                                         \
            state->result[3][i] = x[0];                                         \
        }                                                                       \
        cleanup();                                                              \
    }

DEFINE_IRIW_VECTOR(
    iriw_xmm,
    Vec4u32,
    "movdqa",
    ((Vec4u32){1, 1, 1, 1}),
    keep_vector_state)
DEFINE_IRIW_VECTOR(
    iriw_xmmu,
    Vec4u32,
    "movdqu",
    ((Vec4u32){1, 1, 1, 1}),
    keep_vector_state)
DEFINE_IRIW_VECTOR(
    iriw_ymm,
    Vec8u32,
    "vmovdqa",
    ((Vec8u32){1, 1, 1, 1, 1, 1, 1, 1}),
    clear_ymm_state)
DEFINE_IRIW_VECTOR(
    iriw_ymmu,
    Vec8u32,
    "vmovdqu",
    ((Vec8u32){1, 1, 1, 1, 1, 1, 1, 1}),
    clear_ymm_state)

static __attribute__((noinline, noclone)) uint32_t load32(const void *address)
{
    uint32_t value;
    __asm__ volatile("movl (%1), %0"
                     : "=r"(value)
                     : "r"(address)
                     : "memory");
    return value;
}

static void iriw_call_p1(State *state)
{
    for (size_t i = state->slots; i-- > 0;) {
        gate_wait(state, 1, i);
        state->result[0][i] = load32(slot(state->x, state, i));
        state->result[1][i] = load32(slot(state->y, state, i));
    }
}

static void iriw_call_p3(State *state)
{
    for (size_t i = state->slots; i-- > 0;) {
        gate_wait(state, 3, i);
        state->result[2][i] = load32(slot(state->y, state, i));
        state->result[3][i] = load32(slot(state->x, state, i));
    }
}

typedef uint32_t (*Load32)(const void *);

static Load32 volatile indirect_load32 = load32;

static void iriw_indirect_p1(State *state)
{
    Load32 load = indirect_load32;
    for (size_t i = state->slots; i-- > 0;) {
        gate_wait(state, 1, i);
        state->result[0][i] = load(slot(state->x, state, i));
        state->result[1][i] = load(slot(state->y, state, i));
    }
}

static void iriw_indirect_p3(State *state)
{
    Load32 load = indirect_load32;
    for (size_t i = state->slots; i-- > 0;) {
        gate_wait(state, 3, i);
        state->result[2][i] = load(slot(state->y, state, i));
        state->result[3][i] = load(slot(state->x, state, i));
    }
}

static void mp32_p0(State *state)
{
    for (size_t i = state->slots; i-- > 0;) {
        gate_wait2(state, 0, i);
        __asm__ volatile(
            "movl $1, (%0,%2,4)\n\t"
            "movl $1, (%1,%2,4)"
            :
            : "r"(state->x), "r"(state->y), "r"(i)
            : "memory");
    }
}

static void mp32_fenced_p0(State *state)
{
    for (size_t i = state->slots; i-- > 0;) {
        gate_wait2(state, 0, i);
        __asm__ volatile(
            "movl $1, (%0,%2,4)\n\t"
            "sfence\n\t"
            "movl $1, (%1,%2,4)"
            :
            : "r"(state->x), "r"(state->y), "r"(i)
            : "memory");
    }
}

static void mp32_p1(State *state)
{
    for (size_t i = state->slots; i-- > 0;) {
        uint32_t y;
        uint32_t x;
        gate_wait2(state, 1, i);
        __asm__ volatile(
            "movl (%2,%4,4), %0\n\t"
            "lfence\n\t"
            "movl (%3,%4,4), %1"
            : "=&r"(y), "=&r"(x)
            : "r"(state->y), "r"(state->x), "r"(i)
            : "memory");
        state->result[0][i] = y;
        state->result[1][i] = x;
    }
}

static void mp32_plain_p1(State *state)
{
    for (size_t i = state->slots; i-- > 0;) {
        uint32_t y;
        uint32_t x;
        gate_wait2(state, 1, i);
        __asm__ volatile(
            "movl (%2,%4,4), %0\n\t"
            "movl (%3,%4,4), %1"
            : "=&r"(y), "=&r"(x)
            : "r"(state->y), "r"(state->x), "r"(i)
            : "memory");
        state->result[0][i] = y;
        state->result[1][i] = x;
    }
}

static void wrc_p0(State *state)
{
    for (size_t i = state->slots; i-- > 0;) {
        gate_wait3(state, 0, i);
        __asm__ volatile("movl $1, (%0)"
                         :
                         : "r"(slot(state->x, state, i))
                         : "memory");
    }
}

static void wrc_p1(State *state)
{
    for (size_t i = state->slots; i-- > 0;) {
        uint32_t x;
        gate_wait3(state, 1, i);
        __asm__ volatile(
            "movl (%1), %0\n\t"
            "movl $1, (%2)"
            : "=&r"(x)
            : "r"(slot(state->x, state, i)),
              "r"(slot(state->y, state, i))
            : "memory");
        state->result[0][i] = x;
    }
}

static void wrc_p2(State *state)
{
    for (size_t i = state->slots; i-- > 0;) {
        uint32_t y;
        uint32_t x;
        gate_wait3(state, 2, i);
        __asm__ volatile(
            "movl (%2), %0\n\t"
            "movl (%3), %1"
            : "=&r"(y), "=&r"(x)
            : "r"(slot(state->y, state, i)),
              "r"(slot(state->x, state, i))
            : "memory");
        state->result[1][i] = y;
        state->result[2][i] = x;
    }
}

static void rwc_p0(State *state)
{
    for (size_t i = state->slots; i-- > 0;) {
        gate_wait3(state, 0, i);
        __asm__ volatile("movl $1, (%0)"
                         :
                         : "r"(slot(state->x, state, i))
                         : "memory");
    }
}

static void rwc_p1(State *state)
{
    for (size_t i = state->slots; i-- > 0;) {
        uint32_t x;
        uint32_t y;
        gate_wait3(state, 1, i);
        __asm__ volatile(
            "movl (%2), %0\n\t"
            "movl (%3), %1"
            : "=&r"(x), "=&r"(y)
            : "r"(slot(state->x, state, i)),
              "r"(slot(state->y, state, i))
            : "memory");
        state->result[0][i] = x;
        state->result[1][i] = y;
    }
}

static void rwc_p2(State *state)
{
    for (size_t i = state->slots; i-- > 0;) {
        uint32_t x;
        gate_wait3(state, 2, i);
        __asm__ volatile(
            "movl $1, (%1)\n\t"
            "movl (%2), %0"
            : "=&r"(x)
            : "r"(slot(state->y, state, i)),
              "r"(slot(state->x, state, i))
            : "memory");
        state->result[2][i] = x;
    }
}

static void two_plus_two_p0(State *state)
{
    for (size_t i = state->slots; i-- > 0;) {
        gate_wait2(state, 0, i);
        __asm__ volatile(
            "movl $2, (%0)\n\t"
            "movl $1, (%1)"
            :
            : "r"(slot(state->x, state, i)),
              "r"(slot(state->y, state, i))
            : "memory");
    }
}

static void two_plus_two_p1(State *state)
{
    for (size_t i = state->slots; i-- > 0;) {
        gate_wait2(state, 1, i);
        __asm__ volatile(
            "movl $2, (%0)\n\t"
            "movl $1, (%1)"
            :
            : "r"(slot(state->y, state, i)),
              "r"(slot(state->x, state, i))
            : "memory");
    }
}

static void sb_p0(State *state)
{
    for (size_t i = state->slots; i-- > 0;) {
        uint32_t y;
        gate_wait2(state, 0, i);
        __asm__ volatile(
            "movl $1, (%1,%3,4)\n\t"
            "movl (%2,%3,4), %0"
            : "=&r"(y)
            : "r"(state->x), "r"(state->y), "r"(i)
            : "memory");
        state->result[0][i] = y;
    }
}

static void sb_p1(State *state)
{
    for (size_t i = state->slots; i-- > 0;) {
        uint32_t x;
        gate_wait2(state, 1, i);
        __asm__ volatile(
            "movl $1, (%1,%3,4)\n\t"
            "movl (%2,%3,4), %0"
            : "=&r"(x)
            : "r"(state->y), "r"(state->x), "r"(i)
            : "memory");
        state->result[1][i] = x;
    }
}

static void sb_mfence_p0(State *state)
{
    for (size_t i = state->slots; i-- > 0;) {
        uint32_t y;
        gate_wait2(state, 0, i);
        __asm__ volatile(
            "movl $1, (%1,%3,4)\n\t"
            "mfence\n\t"
            "movl (%2,%3,4), %0"
            : "=&r"(y)
            : "r"(state->x), "r"(state->y), "r"(i)
            : "memory");
        state->result[0][i] = y;
    }
}

static void sb_mfence_p1(State *state)
{
    for (size_t i = state->slots; i-- > 0;) {
        uint32_t x;
        gate_wait2(state, 1, i);
        __asm__ volatile(
            "movl $1, (%1,%3,4)\n\t"
            "mfence\n\t"
            "movl (%2,%3,4), %0"
            : "=&r"(x)
            : "r"(state->y), "r"(state->x), "r"(i)
            : "memory");
        state->result[1][i] = x;
    }
}

static void sb_locked_p0(State *state)
{
    for (size_t i = state->slots; i-- > 0;) {
        uint32_t y;
        gate_wait2(state, 0, i);
        __asm__ volatile(
            "movl $1, (%1,%3,4)\n\t"
            "lock addl $0, (%4)\n\t"
            "movl (%2,%3,4), %0"
            : "=&r"(y)
            : "r"(state->x), "r"(state->y), "r"(i),
              "r"(&state->gate[i])
            : "cc", "memory");
        state->result[0][i] = y;
    }
}

static void sb_locked_p1(State *state)
{
    for (size_t i = state->slots; i-- > 0;) {
        uint32_t x;
        gate_wait2(state, 1, i);
        __asm__ volatile(
            "movl $1, (%1,%3,4)\n\t"
            "lock addl $0, (%4)\n\t"
            "movl (%2,%3,4), %0"
            : "=&r"(x)
            : "r"(state->y), "r"(state->x), "r"(i),
              "r"(&state->gate[i])
            : "cc", "memory");
        state->result[1][i] = x;
    }
}

static const TestCase cases[] = {
    {"iriw8", {iriw8_p0, iriw8_p1, iriw8_p2, iriw8_p3}, 4, IRIW,
     RELAXED_REQUIRED, 4, 0},
    {"iriw16", {iriw16_p0, iriw16_p1, iriw16_p2, iriw16_p3}, 4, IRIW,
     RELAXED_REQUIRED, 4, 0},
    {"iriw32", {iriw32_p0, iriw32_p1, iriw32_p2, iriw32_p3}, 4, IRIW,
     RELAXED_REQUIRED, 4, 0},
    {"iriw64", {iriw64_p0, iriw64_p1, iriw64_p2, iriw64_p3}, 4, IRIW,
     RELAXED_REQUIRED, 8, 0},
    {"iriw-unaligned32", {iriw32_p0, iriw32_p1, iriw32_p2, iriw32_p3}, 4,
     IRIW, RELAXED_REQUIRED, 4, 1},
    {"iriw-unaligned16", {iriw16_p0, iriw16_p1, iriw16_p2, iriw16_p3}, 4,
     IRIW, RELAXED_REQUIRED, 4, 1},
    {"iriw-unaligned64", {iriw64_p0, iriw64_p1, iriw64_p2, iriw64_p3}, 4,
     IRIW, RELAXED_REQUIRED, 8, 1},
    {"iriw-disp32", {iriw_disp_p0, iriw_disp_p1, iriw_disp_p2, iriw_disp_p3},
     4, IRIW, RELAXED_REQUIRED, 4, 0},
    {"iriw-index32", {iriw_index_p0, iriw_index_p1, iriw_index_p2,
                      iriw_index_p3},
     4, IRIW, RELAXED_REQUIRED, 4, 0},
    {"iriw-call32", {iriw32_p0, iriw_call_p1, iriw32_p2, iriw_call_p3},
     4, IRIW, RELAXED_REQUIRED, 4, 0},
    {"iriw-indirect32",
     {iriw32_p0, iriw_indirect_p1, iriw32_p2, iriw_indirect_p3},
     4, IRIW, RELAXED_REQUIRED, 4, 0},
    {"iriw-xmm", {iriw_xmm_p0, iriw_xmm_p1, iriw_xmm_p2, iriw_xmm_p3}, 4,
     IRIW, RELAXED_REQUIRED, 16, 0},
    {"iriw-xmm-unaligned",
     {iriw_xmmu_p0, iriw_xmmu_p1, iriw_xmmu_p2, iriw_xmmu_p3},
     4, IRIW, RELAXED_REQUIRED, 64, 1},
    {"iriw-ymm", {iriw_ymm_p0, iriw_ymm_p1, iriw_ymm_p2, iriw_ymm_p3}, 4,
     IRIW, RELAXED_REQUIRED, 32, 0},
    {"iriw-ymm-unaligned",
     {iriw_ymmu_p0, iriw_ymmu_p1, iriw_ymmu_p2, iriw_ymmu_p3},
     4, IRIW, RELAXED_REQUIRED, 64, 1},
    {"iriw-lfence",
     {iriw32_p0, iriw_lfence_p1, iriw32_p2, iriw_lfence_p3},
     4, IRIW, CONTROL, 4, 0},
    {"iriw-mfence",
     {iriw32_p0, iriw_mfence_p1, iriw32_p2, iriw_mfence_p3},
     4, IRIW, CONTROL, 4, 0},
    {"mp32", {mp32_p0, mp32_plain_p1}, 2, MP, RELAXED_REQUIRED, 4, 0},
    {"mp-storestore", {mp32_p0, mp32_p1}, 2, MP, RELAXED_OPTIONAL, 4, 0},
    {"mp-fenced", {mp32_fenced_p0, mp32_p1}, 2, MP, CONTROL, 4, 0},
    {"wrc", {wrc_p0, wrc_p1, wrc_p2}, 3, WRC, RELAXED_OPTIONAL, 4, 0},
    {"rwc", {rwc_p0, rwc_p1, rwc_p2}, 3, RWC, TSO_ALLOWED, 4, 0},
    {"2+2w", {two_plus_two_p0, two_plus_two_p1}, 2, TWO_PLUS_TWO,
     RELAXED_OPTIONAL, 4, 0},
    {"sb", {sb_p0, sb_p1}, 2, SB, TSO_ALLOWED, 4, 0},
    {"sb-mfence", {sb_mfence_p0, sb_mfence_p1}, 2, SB, CONTROL, 4, 0},
    {"sb-locked", {sb_locked_p0, sb_locked_p1}, 2, SB, CONTROL, 4, 0},
};

static void *allocate(size_t bytes)
{
    void *allocation = NULL;
    size_t rounded = (bytes + 63) & ~(size_t)63;
    if (posix_memalign(&allocation, 64, rounded) != 0) {
        perror("posix_memalign");
        exit(2);
    }
    memset(allocation, 0, rounded);
    return allocation;
}

static void choose_cpus(State *state)
{
    cpu_set_t available;
    int cpus[CPU_SETSIZE];
    unsigned count = 0;

    CPU_ZERO(&available);
    if (sched_getaffinity(0, sizeof(available), &available) != 0) {
        perror("sched_getaffinity");
        exit(2);
    }
    for (int cpu = 0; cpu < CPU_SETSIZE; ++cpu) {
        if (CPU_ISSET(cpu, &available))
            cpus[count++] = cpu;
    }
    if (count < 2) {
        fprintf(stderr, "TSO ordering tests require two available CPUs\n");
        exit(2);
    }
    state->cpus[0] = cpus[0];
    state->cpus[1] = cpus[count - 1];
    if (count >= ACTOR_COUNT) {
        state->cpus[2] = cpus[count / 3];
        state->cpus[3] = cpus[(count * 2) / 3];
    } else {
        state->cpus[2] = cpus[0];
        state->cpus[3] = cpus[count - 1];
    }
}

static void pin_current(int cpu)
{
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(cpu, &set);
    int error = pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
    if (error != 0) {
        fprintf(stderr, "pthread_setaffinity_np(%d): %s\n", cpu, strerror(error));
        exit(2);
    }
}

static void prime_locations(const State *state, unsigned actor)
{
    uint32_t seed = 0x9e3779b9u ^ actor;
    for (size_t i = state->slots; i-- > 0;) {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        if ((seed & 1)
            && *(const volatile uint32_t *)slot(state->x, state, i) != 0)
            abort();
        if ((seed & 2)
            && *(const volatile uint32_t *)slot(state->y, state, i) != 0)
            abort();
    }
}

static void *run_actor(void *opaque)
{
    Worker *worker = opaque;
    pin_current(worker->state->cpus[worker->id]);
    if (worker->state->prime)
        prime_locations(worker->state, worker->id);
    pthread_barrier_wait(&worker->state->start);
    __asm__ volatile("mfence" : : : "memory");
    worker->actor(worker->state);
    __asm__ volatile("mfence" : : : "memory");
    return NULL;
}

static uint64_t count_forbidden(const State *state, Outcome outcome)
{
    uint64_t count = 0;
    for (size_t i = 0; i < state->slots; ++i) {
        if (outcome == IRIW) {
            count += state->result[0][i] == 1
                && state->result[1][i] == 0
                && state->result[2][i] == 1
                && state->result[3][i] == 0;
        } else if (outcome == MP) {
            count += state->result[0][i] == 1
                && state->result[1][i] == 0;
        } else if (outcome == WRC) {
            count += state->result[0][i] == 1
                && state->result[1][i] == 1
                && state->result[2][i] == 0;
        } else if (outcome == RWC) {
            count += state->result[0][i] == 1
                && state->result[1][i] == 0
                && state->result[2][i] == 0;
        } else if (outcome == TWO_PLUS_TWO) {
            uint32_t x = *(const uint32_t *)slot(state->x, state, i);
            uint32_t y = *(const uint32_t *)slot(state->y, state, i);
            count += x == 2 && y == 2;
        } else {
            count += state->result[0][i] == 0
                && state->result[1][i] == 0;
        }
    }
    return count;
}

static uint64_t run_case(const TestCase *test, size_t slots)
{
    State state = {
        .slots = slots,
        .stride = test->stride,
        .offset = test->offset,
        .prime = test->outcome != IRIW,
    };
    Worker workers[ACTOR_COUNT];
    pthread_t threads[ACTOR_COUNT];
    size_t data_bytes = slots * test->stride + test->offset + 64;

    state.x = allocate(data_bytes);
    state.y = allocate(data_bytes);
    state.gate = allocate(slots * sizeof(*state.gate));
    for (unsigned i = 0; i < ACTOR_COUNT; ++i)
        state.result[i] = allocate(slots * sizeof(*state.result[i]));
    choose_cpus(&state);

    if (pthread_barrier_init(&state.start, NULL, test->actor_count) != 0) {
        perror("pthread_barrier_init");
        exit(2);
    }
    for (unsigned i = 0; i < test->actor_count; ++i) {
        workers[i] = (Worker){
            .state = &state,
            .actor = test->actors[i],
            .id = i,
        };
        int error = pthread_create(&threads[i], NULL, run_actor, &workers[i]);
        if (error != 0) {
            fprintf(stderr, "pthread_create: %s\n", strerror(error));
            exit(2);
        }
    }
    for (unsigned i = 0; i < test->actor_count; ++i)
        pthread_join(threads[i], NULL);

    uint64_t forbidden = count_forbidden(&state, test->outcome);
    pthread_barrier_destroy(&state.start);
    free((void *)state.gate);
    for (unsigned i = 0; i < ACTOR_COUNT; ++i)
        free(state.result[i]);
    free(state.y);
    free(state.x);
    return forbidden;
}

static size_t parse_slots(const char *text)
{
    char *end;
    unsigned long value = strtoul(text, &end, 10);
    if (*text == '\0' || *end != '\0' || value == 0 || value > UINT32_MAX) {
        fprintf(stderr, "invalid slot count: %s\n", text);
        exit(2);
    }
    return value;
}

static int check_result(
    const TestCase *test,
    uint64_t forbidden,
    const char *expectation)
{
    if (strcmp(expectation, "observe") == 0)
        return 0;
    if (strcmp(expectation, "tso") == 0)
        return test->strength != TSO_ALLOWED && forbidden != 0;
    if (strcmp(expectation, "relaxed") != 0) {
        fprintf(stderr, "unknown expectation: %s\n", expectation);
        exit(2);
    }
    if (test->strength == RELAXED_REQUIRED)
        return forbidden == 0;
    if (test->strength == CONTROL)
        return forbidden != 0;
    return 0;
}

int main(int argc, char **argv)
{
    const char *selected = argc > 1 ? argv[1] : "all";
    const char *expectation = argc > 2 ? argv[2] : "observe";
    size_t slots = argc > 3 ? parse_slots(argv[3]) : DEFAULT_SLOTS;
    int matched = 0;
    int failed = 0;

    setvbuf(stdout, NULL, _IONBF, 0);
    setvbuf(stderr, NULL, _IONBF, 0);
    for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); ++i) {
        const TestCase *test = &cases[i];
        if (strcmp(selected, "all") != 0
            && strcmp(selected, test->name) != 0)
            continue;
        matched = 1;
        uint64_t forbidden = 0;
        unsigned attempts = 0;
        do {
            forbidden += run_case(test, slots);
            ++attempts;
        } while (strcmp(expectation, "relaxed") == 0
                 && test->strength == RELAXED_REQUIRED
                 && forbidden == 0
                 && attempts < MAX_RELAXED_ATTEMPTS);
        int case_failed = check_result(test, forbidden, expectation);
        const char *status = case_failed
            ? "FAIL"
            : test->strength == TSO_ALLOWED ? "OBS " : "PASS";
        printf(
            "%s %-18s forbidden=%llu slots=%zu attempts=%u\n",
            status,
            test->name,
            (unsigned long long)forbidden,
            slots * attempts,
            attempts);
        failed |= case_failed;
    }
    if (!matched) {
        fprintf(stderr, "unknown test: %s\n", selected);
        return 2;
    }
    return failed;
}
