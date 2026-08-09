#define _GNU_SOURCE

#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    _Alignas(64) volatile uint32_t value;
    uint8_t padding[60];
} CacheLine;

typedef struct TestState TestState;
typedef void (*Actor)(TestState *);
typedef int (*Forbidden)(const TestState *);

typedef struct {
    const char *name;
    Actor actors[4];
    unsigned actor_count;
    Forbidden forbidden;
} TestCase;

typedef struct {
    TestState *state;
    Actor actor;
} Worker;

struct TestState {
    CacheLine x;
    CacheLine y;
    CacheLine scratch;
    CacheLine result[4];
    pthread_barrier_t start;
    pthread_barrier_t done;
    unsigned iterations;
};

static int cold_lines;

static void store_x(TestState *s)
{
    __asm__ volatile("movl $1, (%0)" : : "r"(&s->x.value) : "memory");
}

static void store_y(TestState *s)
{
    __asm__ volatile("movl $1, (%0)" : : "r"(&s->y.value) : "memory");
}

static void mp_writer(TestState *s)
{
    __asm__ volatile(
        "movl $1, (%0)\n\t"
        "movl $1, (%1)"
        :
        : "r"(&s->x.value), "r"(&s->y.value)
        : "memory");
}

static void mp_writer_fenced(TestState *s)
{
    __asm__ volatile(
        "movl $1, (%0)\n\t"
        "sfence\n\t"
        "movl $1, (%1)"
        :
        : "r"(&s->x.value), "r"(&s->y.value)
        : "memory");
}

static void mp_reader(TestState *s)
{
    uint32_t y;
    uint32_t x;
    __asm__ volatile(
        "movl (%2), %0\n\t"
        "movl (%3), %1"
        : "=&r"(y), "=&r"(x)
        : "r"(&s->y.value), "r"(&s->x.value)
        : "memory");
    s->result[0].value = y;
    s->result[1].value = x;
}

static void mp_reader_fenced(TestState *s)
{
    uint32_t y;
    uint32_t x;
    __asm__ volatile(
        "movl (%2), %0\n\t"
        "lfence\n\t"
        "movl (%3), %1"
        : "=&r"(y), "=&r"(x)
        : "r"(&s->y.value), "r"(&s->x.value)
        : "memory");
    s->result[0].value = y;
    s->result[1].value = x;
}

static int mp_forbidden(const TestState *s)
{
    return s->result[0].value == 1 && s->result[1].value == 0;
}

static void lb_left(TestState *s)
{
    uint32_t x;
    __asm__ volatile(
        "movl (%1), %0\n\t"
        "movl $1, (%2)"
        : "=&r"(x)
        : "r"(&s->x.value), "r"(&s->y.value)
        : "memory");
    s->result[0].value = x;
}

static void lb_right(TestState *s)
{
    uint32_t y;
    __asm__ volatile(
        "movl (%1), %0\n\t"
        "movl $1, (%2)"
        : "=&r"(y)
        : "r"(&s->y.value), "r"(&s->x.value)
        : "memory");
    s->result[1].value = y;
}

static int lb_forbidden(const TestState *s)
{
    return s->result[0].value == 1 && s->result[1].value == 1;
}

static void wrc_middle(TestState *s)
{
    uint32_t x;
    __asm__ volatile(
        "movl (%1), %0\n\t"
        "movl $1, (%2)"
        : "=&r"(x)
        : "r"(&s->x.value), "r"(&s->y.value)
        : "memory");
    s->result[0].value = x;
}

static void wrc_reader(TestState *s)
{
    uint32_t y;
    uint32_t x;
    __asm__ volatile(
        "movl (%2), %0\n\t"
        "movl (%3), %1"
        : "=&r"(y), "=&r"(x)
        : "r"(&s->y.value), "r"(&s->x.value)
        : "memory");
    s->result[1].value = y;
    s->result[2].value = x;
}

static int wrc_forbidden(const TestState *s)
{
    return s->result[0].value == 1
        && s->result[1].value == 1
        && s->result[2].value == 0;
}

static void iriw_read_xy(TestState *s)
{
    uint32_t x;
    uint32_t y;
    __asm__ volatile(
        "movl (%2), %0\n\t"
        "movl (%3), %1"
        : "=&r"(x), "=&r"(y)
        : "r"(&s->x.value), "r"(&s->y.value)
        : "memory");
    s->result[0].value = x;
    s->result[1].value = y;
}

static void iriw_read_yx(TestState *s)
{
    uint32_t y;
    uint32_t x;
    __asm__ volatile(
        "movl (%2), %0\n\t"
        "movl (%3), %1"
        : "=&r"(y), "=&r"(x)
        : "r"(&s->y.value), "r"(&s->x.value)
        : "memory");
    s->result[2].value = y;
    s->result[3].value = x;
}

static int iriw_forbidden(const TestState *s)
{
    return s->result[0].value == 1
        && s->result[1].value == 0
        && s->result[2].value == 1
        && s->result[3].value == 0;
}

static void locked_left(TestState *s)
{
    uint32_t y;
    __asm__ volatile(
        "movl $1, (%1)\n\t"
        "lock addl $0, (%2)\n\t"
        "movl (%3), %0"
        : "=&r"(y)
        : "r"(&s->x.value), "r"(&s->scratch.value), "r"(&s->y.value)
        : "cc", "memory");
    s->result[0].value = y;
}

static void locked_right(TestState *s)
{
    uint32_t x;
    __asm__ volatile(
        "movl $1, (%1)\n\t"
        "lock addl $0, (%2)\n\t"
        "movl (%3), %0"
        : "=&r"(x)
        : "r"(&s->y.value), "r"(&s->scratch.value), "r"(&s->x.value)
        : "cc", "memory");
    s->result[1].value = x;
}

static int locked_forbidden(const TestState *s)
{
    return s->result[0].value == 0 && s->result[1].value == 0;
}

static const TestCase cases[] = {
    {"mp", {mp_writer, mp_reader}, 2, mp_forbidden},
    {"mp-ss", {mp_writer, mp_reader_fenced}, 2, mp_forbidden},
    {"mp-ll", {mp_writer_fenced, mp_reader}, 2, mp_forbidden},
    {"lb", {lb_left, lb_right}, 2, lb_forbidden},
    {"wrc", {store_x, wrc_middle, wrc_reader}, 3, wrc_forbidden},
    {"iriw", {store_x, store_y, iriw_read_xy, iriw_read_yx}, 4, iriw_forbidden},
    {"locked", {locked_left, locked_right}, 2, locked_forbidden},
};

static void reset_state(TestState *s)
{
    s->x.value = 0;
    s->y.value = 0;
    s->scratch.value = 0;
    for (unsigned i = 0; i < 4; ++i)
        s->result[i].value = 0;
    if (cold_lines) {
        __asm__ volatile(
            "clflush (%0)\n\t"
            "clflush (%1)\n\t"
            "mfence"
            :
            : "r"(&s->x.value), "r"(&s->y.value)
            : "memory");
    }
}

static void *run_actor(void *opaque)
{
    Worker *worker = opaque;
    TestState *s = worker->state;
    for (unsigned i = 0; i < s->iterations; ++i) {
        pthread_barrier_wait(&s->start);
        worker->actor(s);
        pthread_barrier_wait(&s->done);
    }
    return NULL;
}

static void run_case(const TestCase *test, unsigned iterations)
{
    TestState state = {.iterations = iterations};
    Worker workers[4];
    pthread_t threads[4];

    if (pthread_barrier_init(&state.start, NULL, test->actor_count + 1) != 0
        || pthread_barrier_init(&state.done, NULL, test->actor_count + 1) != 0) {
        perror("pthread_barrier_init");
        exit(2);
    }

    for (unsigned i = 0; i < test->actor_count; ++i) {
        workers[i] = (Worker){.state = &state, .actor = test->actors[i]};
        if (pthread_create(&threads[i], NULL, run_actor, &workers[i]) != 0) {
            perror("pthread_create");
            exit(2);
        }
    }

    for (unsigned iteration = 0; iteration < iterations; ++iteration) {
        reset_state(&state);
        pthread_barrier_wait(&state.start);
        pthread_barrier_wait(&state.done);
        if (test->forbidden(&state)) {
            fprintf(
                stderr,
                "TSO violation: %s at iteration %u, results=%u,%u,%u,%u\n",
                test->name,
                iteration,
                state.result[0].value,
                state.result[1].value,
                state.result[2].value,
                state.result[3].value);
            abort();
        }
    }

    for (unsigned i = 0; i < test->actor_count; ++i)
        pthread_join(threads[i], NULL);
    pthread_barrier_destroy(&state.start);
    pthread_barrier_destroy(&state.done);
    printf("PASS %-6s %u iterations\n", test->name, iterations);
}

static unsigned parse_iterations(const char *text)
{
    char *end;
    unsigned long value = strtoul(text, &end, 10);
    if (*text == '\0' || *end != '\0' || value == 0 || value > UINT32_MAX) {
        fprintf(stderr, "invalid iteration count: %s\n", text);
        exit(2);
    }
    return (unsigned)value;
}

int main(int argc, char **argv)
{
    const char *selected = argc > 1 ? argv[1] : "all";
    unsigned iterations = argc > 2 ? parse_iterations(argv[2]) : 100000;
    int matched = 0;

    cold_lines = getenv("TSO_LITMUS_COLD") != NULL;
    setvbuf(stdout, NULL, _IONBF, 0);
    setvbuf(stderr, NULL, _IONBF, 0);
    for (unsigned i = 0; i < sizeof(cases) / sizeof(cases[0]); ++i) {
        if (strcmp(selected, "all") != 0 && strcmp(selected, cases[i].name) != 0)
            continue;
        matched = 1;
        run_case(&cases[i], iterations);
    }
    if (!matched) {
        fprintf(stderr, "unknown test: %s\n", selected);
        return 2;
    }
    return 0;
}
