#define _GNU_SOURCE

#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <sys/time.h>
#include <ucontext.h>

static volatile sig_atomic_t signal_count;
static volatile sig_atomic_t redirect_pending;
static volatile sig_atomic_t redirect_seen;
static volatile sig_atomic_t register_pending;
static volatile sig_atomic_t register_seen;
static volatile sig_atomic_t flags_pending;
static volatile sig_atomic_t flags_seen;
static volatile sig_atomic_t forwarding_pending;
static volatile sig_atomic_t forwarding_seen;
static volatile sig_atomic_t dead_write_pending;
static volatile sig_atomic_t dead_write_seen;
static volatile sig_atomic_t dead_write_window;
static volatile sig_atomic_t dead_write_mismatch;
static volatile sig_atomic_t nested_phase;
static volatile sig_atomic_t nested_depth;
static volatile sig_atomic_t nested_seen;
static volatile uintptr_t redirect_ip;

extern void async_signal_avx(const uint32_t *input, unsigned int iterations, uint32_t *output);

static void on_alarm(int signal, siginfo_t *info, void *raw_context)
{
    (void)signal;
    (void)info;
    const sig_atomic_t depth = ++nested_depth;
    signal_count++;
    if (redirect_pending) {
        ucontext_t *context = raw_context;
        context->uc_mcontext.gregs[REG_RIP] = (greg_t)redirect_ip;
        redirect_pending = 0;
        redirect_seen = 1;
    }
    if (register_pending) {
        ucontext_t *context = raw_context;
        context->uc_mcontext.gregs[REG_RAX] = (greg_t)0x123456789abcdef0ULL;
        register_pending = 0;
        register_seen = 1;
    }
    if (flags_pending) {
        ucontext_t *context = raw_context;
        context->uc_mcontext.gregs[REG_EFL] |= 1;
        flags_pending = 0;
        flags_seen = 1;
    }
    if (forwarding_pending) {
        forwarding_pending = 0;
        forwarding_seen = 1;
    }
    if (dead_write_pending) {
        ucontext_t *context = raw_context;
        if (dead_write_window && context->uc_mcontext.gregs[REG_RAX] != 1) {
            dead_write_mismatch = 1;
        }
        dead_write_pending = 0;
        dead_write_seen = 1;
    }
    if (nested_phase && depth == 1) {
        const sig_atomic_t target = signal_count + 1;
        for (unsigned int spin = 0; spin < 10000000 && signal_count < target; spin++) {
            __asm__ volatile("" ::: "memory");
        }
    } else if (nested_phase && depth > 1) {
        nested_seen = 1;
    }
    nested_depth--;
}

static uintptr_t read_rsp(void)
{
    uintptr_t rsp;
    __asm__ volatile("mov %%rsp, %0" : "=r"(rsp));
    return rsp;
}

int main(void)
{
    struct sigaction action;
    memset(&action, 0, sizeof(action));
    action.sa_sigaction = on_alarm;
    action.sa_flags = SA_SIGINFO | SA_NODEFER;
    sigemptyset(&action.sa_mask);
    if (sigaction(SIGALRM, &action, NULL) != 0) {
        perror("sigaction");
        return 1;
    }

    const struct itimerval redirect_timer = {
        .it_interval = { .tv_sec = 0, .tv_usec = 1000 },
        .it_value = { .tv_sec = 0, .tv_usec = 1000 },
    };
    if (setitimer(ITIMER_REAL, &redirect_timer, NULL) != 0) {
        perror("setitimer redirect");
        return 1;
    }
    __asm__ volatile(
        "leaq 2f(%%rip), %%rax\n"
        "movq %%rax, redirect_ip(%%rip)\n"
        "movl $1, redirect_pending(%%rip)\n"
        "1: cmpl $0, redirect_pending(%%rip)\n"
        "jne 1b\n"
        "ud2\n"
        "2:\n"
        ::: "rax", "cc", "memory");

    if (!redirect_seen) {
        fprintf(stderr, "async signal did not honor the edited RIP\n");
        return 2;
    }

    uint64_t register_value;
    __asm__ volatile(
        "xor %%rax, %%rax\n"
        "movl $1, register_pending(%%rip)\n"
        "1: cmpl $0, register_pending(%%rip)\n"
        "jne 1b\n"
        "mov %%rax, %[value]\n"
        : [value] "=r"(register_value)
        :
        : "rax", "cc", "memory");
    if (!register_seen || register_value != 0x123456789abcdef0ULL) {
        fprintf(stderr, "async signal did not honor the edited register\n");
        return 2;
    }

    unsigned char carry;
    __asm__ volatile(
        "clc\n"
        "movl $1, flags_pending(%%rip)\n"
        "1: movl flags_pending(%%rip), %%ecx\n"
        "jrcxz 2f\n"
        "jmp 1b\n"
        "2: setc %[carry]\n"
        : [carry] "=q"(carry)
        :
        : "rcx", "cc", "memory");
    if (!flags_seen || carry == 0) {
        fprintf(stderr, "async signal did not honor the edited flags\n");
        return 2;
    }

    const struct itimerval forwarding_timer = {
        .it_value = { .tv_sec = 0, .tv_usec = 1000 },
    };
    forwarding_pending = 1;
    if (setitimer(ITIMER_REAL, &forwarding_timer, NULL) != 0) {
        perror("setitimer forwarding");
        return 1;
    }
    __asm__ volatile(
        "mov $0x123456789abcdef0, %%rdi\n"
        "1:\n"
        "mov %%rdi, %%rax\n"
        "lea 1(%%r11), %%r11\n"
        "lea 1(%%r11), %%r11\n"
        "lea 1(%%r11), %%r11\n"
        "lea 1(%%r11), %%r11\n"
        "lea 1(%%r11), %%r11\n"
        "lea 1(%%r11), %%r11\n"
        "shr $4, %%rax\n"
        "cmpl $0, forwarding_pending(%%rip)\n"
        "jne 1b\n"
        ::: "rax", "rdi", "r11", "cc", "memory");
    if (!forwarding_seen) {
        fprintf(stderr, "async signal was lost inside a forwarded write\n");
        return 2;
    }

    for (unsigned int attempt = 0; attempt < 8; attempt++) {
        dead_write_pending = 1;
        dead_write_seen = 0;
        dead_write_window = 0;
        dead_write_mismatch = 0;
        if (setitimer(ITIMER_REAL, &forwarding_timer, NULL) != 0) {
            perror("setitimer overwritten write");
            return 1;
        }
        __asm__ volatile(
            "1:\n"
            "mov $1, %%eax\n"
            "movl $1, dead_write_window(%%rip)\n"
            ".rept 32\n"
            "lea 1(%%r11), %%r11\n"
            ".endr\n"
            "movl $0, dead_write_window(%%rip)\n"
            "mov $2, %%eax\n"
            "cmpl $0, dead_write_pending(%%rip)\n"
            "jne 1b\n"
            ::: "rax", "r11", "cc", "memory");
        if (!dead_write_seen) {
            fprintf(stderr, "async signal was lost after an overwritten write\n");
            return 2;
        }
        if (dead_write_mismatch) {
            fprintf(stderr, "async signal observed an incorrect overwritten register\n");
            return 2;
        }
    }

    const struct itimerval nested_timer = {
        .it_interval = { .tv_sec = 0, .tv_usec = 100 },
        .it_value = { .tv_sec = 0, .tv_usec = 100 },
    };
    nested_phase = 1;
    if (setitimer(ITIMER_REAL, &nested_timer, NULL) != 0) {
        perror("setitimer nested");
        return 1;
    }
    for (unsigned int spin = 0; spin < 100000000 && !nested_seen; spin++) {
        __asm__ volatile("" ::: "memory");
    }
    const struct itimerval stopped = {0};
    if (setitimer(ITIMER_REAL, &stopped, NULL) != 0) {
        perror("setitimer nested stop");
        return 1;
    }
    nested_phase = 0;
    if (!nested_seen) {
        fprintf(stderr, "nested async signal was not delivered\n");
        return 2;
    }

    uint32_t avx_input[128] __attribute__((aligned(32)));
    uint32_t avx_expected[128] __attribute__((aligned(32)));
    uint32_t avx_actual[128] __attribute__((aligned(32)));
    for (unsigned int lane = 0; lane < 128; lane++) {
        avx_input[lane] = 0x9e3779b9U * (lane + 1U) ^ 0xa5a5a5a5U;
    }

    sigset_t alarm_set;
    sigset_t previous_mask;
    sigemptyset(&alarm_set);
    sigaddset(&alarm_set, SIGALRM);
    if (sigprocmask(SIG_BLOCK, &alarm_set, &previous_mask) != 0) {
        perror("sigprocmask block");
        return 1;
    }
    async_signal_avx(avx_input, 1000000, avx_expected);
    if (sigprocmask(SIG_SETMASK, &previous_mask, NULL) != 0) {
        perror("sigprocmask restore");
        return 1;
    }

    signal_count = 0;
    const struct itimerval timer = {
        .it_interval = { .tv_sec = 0, .tv_usec = 20 },
        .it_value = { .tv_sec = 0, .tv_usec = 20 },
    };
    if (setitimer(ITIMER_REAL, &timer, NULL) != 0) {
        perror("setitimer");
        return 1;
    }

    const uint64_t iterations = 100000000;
    uint64_t value;
    uint64_t errors;
    const uintptr_t rsp_before = read_rsp();
    __asm__ volatile(
        "mov %[iterations], %%rcx\n"
        "xor %%rax, %%rax\n"
        "xor %%r8, %%r8\n"
        "1:\n"
        "push %%rax\n"
        "pop %%rdx\n"
        "xor %%rax, %%rdx\n"
        "or %%rdx, %%r8\n"
        "inc %%rax\n"
        "dec %%rcx\n"
        "jnz 1b\n"
        "mov %%rax, %[value]\n"
        "mov %%r8, %[errors]\n"
        : [value] "=r"(value), [errors] "=r"(errors)
        : [iterations] "r"(iterations)
        : "rax", "rcx", "rdx", "r8", "cc", "memory");
    const uintptr_t rsp_after = read_rsp();
    async_signal_avx(avx_input, 1000000, avx_actual);

    if (setitimer(ITIMER_REAL, &stopped, NULL) != 0) {
        perror("setitimer stop");
        return 1;
    }

    const int avx_mismatch = memcmp(avx_actual, avx_expected, sizeof(avx_actual)) != 0;
    if (rsp_before != rsp_after || value != iterations || errors != 0 || signal_count == 0
        || avx_mismatch) {
        fprintf(stderr,
                "async-signal-boundary failed: rsp=%#lx/%#lx value=%lu errors=%#lx signals=%d avx=%d\n",
                (unsigned long)rsp_before,
                (unsigned long)rsp_after,
                (unsigned long)value,
                (unsigned long)errors,
                signal_count,
                avx_mismatch);
        return 2;
    }

    printf("async-signal-boundary-ok signals=%d\n", signal_count);
    return 0;
}
