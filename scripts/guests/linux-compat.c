#define _GNU_SOURCE

#include <pthread.h>
#include <signal.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/wait.h>
#include <ucontext.h>
#include <unistd.h>

static atomic_long counter;
static atomic_int signals;
static volatile sig_atomic_t trap_count;
static volatile sig_atomic_t trap_si_code;
static volatile uintptr_t trap_rip;
static volatile sig_atomic_t fault_count;
static void *fault_page;
static size_t fault_page_size;
static int notify_worker;
static _Alignas(16) uint8_t signal_stack[64 * 1024];

static void on_signal(int signal, siginfo_t *info, void *context) {
    if (signal == SIGUSR1 && info != NULL && context != NULL) {
        atomic_fetch_add_explicit(&signals, 1, memory_order_relaxed);
    }
}

static void on_trap(int signal, siginfo_t *info, void *context) {
    if (signal != SIGTRAP || info == NULL || context == NULL) {
        trap_si_code = -1;
        return;
    }
    if (trap_si_code == 0) {
        trap_si_code = info->si_code;
    }
    ++trap_count;
#if defined(__x86_64__)
    ucontext_t *machine = context;
    trap_rip = (uintptr_t)machine->uc_mcontext.gregs[REG_RIP];
    machine->uc_mcontext.gregs[REG_EFL] &= ~(1u << 8);
#else
#error "linux-compat requires an x86-64 guest compiler"
#endif
}

static void on_fault(int signal, siginfo_t *info, void *context) {
    (void)context;
    uintptr_t address = info == NULL ? 0 : (uintptr_t)info->si_addr;
    uintptr_t start = (uintptr_t)fault_page;
    if (signal != SIGSEGV
        || fault_page == NULL
        || address < start
        || address >= start + fault_page_size
        || mprotect(fault_page, fault_page_size, PROT_READ | PROT_WRITE) != 0) {
        _exit(90);
    }
    ++fault_count;
}

static void *worker(void *argument) {
    (void)argument;
    for (int index = 0; index < 100000; ++index) {
        atomic_fetch_add_explicit(&counter, 1, memory_order_relaxed);
    }
    if (notify_worker && pthread_kill(pthread_self(), SIGUSR1) != 0) {
        abort();
    }
    return NULL;
}

static int install_signal_handler(int use_altstack) {
    stack_t stack = {
        .ss_sp = signal_stack,
        .ss_size = sizeof(signal_stack),
    };
    struct sigaction action = {
        .sa_sigaction = on_signal,
        .sa_flags = SA_SIGINFO | (use_altstack ? SA_ONSTACK : 0),
    };
    sigemptyset(&action.sa_mask);
    if ((use_altstack && sigaltstack(&stack, NULL) != 0)
        || sigaction(SIGUSR1, &action, NULL) != 0) {
        return 1;
    }

    return 0;
}

static int test_threads(void) {
    atomic_store_explicit(&counter, 0, memory_order_relaxed);
    atomic_store_explicit(&signals, 0, memory_order_relaxed);
    notify_worker = 0;

    pthread_t first;
    pthread_t second;
    if (pthread_create(&first, NULL, worker, NULL) != 0
        || pthread_create(&second, NULL, worker, NULL) != 0
        || pthread_join(first, NULL) != 0
        || pthread_join(second, NULL) != 0) {
        return 2;
    }

    if (atomic_load_explicit(&counter, memory_order_relaxed) != 200000
        || atomic_load_explicit(&signals, memory_order_relaxed) != 0) {
        return 3;
    }
    return 0;
}

static int test_main_signal(int use_altstack) {
    atomic_store_explicit(&signals, 0, memory_order_relaxed);
    if (install_signal_handler(use_altstack) != 0 || raise(SIGUSR1) != 0) {
        return 1;
    }
    return atomic_load_explicit(&signals, memory_order_relaxed) == 1 ? 0 : 2;
}

static int test_thread_signal(int concurrent, int use_altstack) {
    atomic_store_explicit(&counter, 0, memory_order_relaxed);
    atomic_store_explicit(&signals, 0, memory_order_relaxed);
    notify_worker = 1;
    if (install_signal_handler(use_altstack) != 0) {
        return 1;
    }

    pthread_t first;
    pthread_t second;
    if (pthread_create(&first, NULL, worker, NULL) != 0
        || (concurrent && pthread_create(&second, NULL, worker, NULL) != 0)
        || pthread_join(first, NULL) != 0
        || (concurrent && pthread_join(second, NULL) != 0)) {
        return 2;
    }
    const long expected = concurrent ? 200000 : 100000;
    return atomic_load_explicit(&counter, memory_order_relaxed) == expected
            && atomic_load_explicit(&signals, memory_order_relaxed) == (concurrent ? 2 : 1)
        ? 0
        : 3;
}

static int test_memory(void) {
    uint8_t *page = mmap(NULL, 4096, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (page == MAP_FAILED) {
        return 1;
    }
    for (size_t index = 0; index < 4096; ++index) {
        page[index] = (uint8_t)(index * 17);
    }
    if (page[4095] != (uint8_t)(4095 * 17) || munmap(page, 4096) != 0) {
        return 2;
    }
    return 0;
}

static int test_process(void) {
    pid_t child = fork();
    if (child == 0) {
        _exit(42);
    }
    int status = 0;
    if (child < 0 || waitpid(child, &status, 0) != child || !WIFEXITED(status)
        || WEXITSTATUS(status) != 42) {
        return 1;
    }
    return 0;
}

typedef int (*JitFunction)(void);

static int call_jit(uint8_t *code) {
    return ((JitFunction)(void *)code)();
}

static void emit_return_constant(uint8_t *code, uint32_t value) {
    code[0] = 0xB8; // mov eax, imm32
    memcpy(&code[1], &value, sizeof(value));
    code[5] = 0xC3; // ret
}

static void serialize_code_stream(void) {
    uint32_t eax = 0;
    uint32_t ebx;
    uint32_t ecx;
    uint32_t edx;
    __asm__ volatile(
        "cpuid"
        : "+a"(eax), "=b"(ebx), "=c"(ecx), "=d"(edx)
        :
        : "memory");
}

struct SmcThreadCase {
    uint8_t *code;
    atomic_uint phase;
};

static void wait_for_phase(atomic_uint *phase, unsigned expected) {
    while (atomic_load_explicit(phase, memory_order_acquire) != expected) {
        __asm__ volatile("pause");
    }
}

static void *smc_writer(void *argument) {
    struct SmcThreadCase *test = argument;
    for (unsigned value = 1; value <= 32; ++value) {
        wait_for_phase(&test->phase, value * 2 - 1);
        memcpy(&test->code[1], &value, sizeof(value));
        __builtin___clear_cache((char *)test->code, (char *)test->code + 6);
        atomic_store_explicit(&test->phase, value * 2, memory_order_release);
    }
    return NULL;
}

static int test_smc_alias(void) {
    const size_t page_size = (size_t)sysconf(_SC_PAGESIZE);
    int alias_fd = memfd_create("cross86-smc", MFD_CLOEXEC);
    if (alias_fd < 0 || ftruncate(alias_fd, (off_t)page_size) != 0) {
        return 1;
    }
    uint8_t *write_alias = mmap(
        NULL,
        page_size,
        PROT_READ | PROT_WRITE,
        MAP_SHARED,
        alias_fd,
        0);
    uint8_t *exec_alias = mmap(
        NULL,
        page_size,
        PROT_READ | PROT_EXEC,
        MAP_SHARED,
        alias_fd,
        0);
    if (write_alias == MAP_FAILED || exec_alias == MAP_FAILED) {
        return 2;
    }

    emit_return_constant(write_alias, 21);
    __builtin___clear_cache((char *)exec_alias, (char *)exec_alias + 6);
    if (call_jit(exec_alias) != 21) {
        return 3;
    }
    uint32_t alias_value = 22;
    memcpy(&write_alias[1], &alias_value, sizeof(alias_value));
    __builtin___clear_cache((char *)exec_alias, (char *)exec_alias + 6);
    serialize_code_stream();
    if (call_jit(exec_alias) != 22) {
        return 4;
    }
    return munmap(write_alias, page_size) == 0
            && munmap(exec_alias, page_size) == 0
            && close(alias_fd) == 0
        ? 0
        : 5;
}

static int test_smc(void) {
    const size_t page_size = (size_t)sysconf(_SC_PAGESIZE);
    uint8_t *page = mmap(
        NULL,
        page_size * 2,
        PROT_READ | PROT_WRITE | PROT_EXEC,
        MAP_PRIVATE | MAP_ANONYMOUS,
        -1,
        0);
    if (page == MAP_FAILED) {
        return 1;
    }

    emit_return_constant(page, 1);
    if (call_jit(page) != 1) {
        return 2;
    }
    page[1] = 2;
    __builtin___clear_cache((char *)page, (char *)page + 6);
    if (call_jit(page) != 2) {
        return 3;
    }

    // The first instruction modifies the immediate of the following MOV in
    // the same translated block, forcing precise inline-SMC recovery.
    static const uint8_t inline_smc[] = {
        0xC6, 0x05, 0x01, 0x00, 0x00, 0x00, 0x02, // mov byte [rip+1],2
        0xB8, 0x01, 0x00, 0x00, 0x00,             // mov eax,1 -> patched to 2
        0xC3,                                      // ret
    };
    uint8_t *inline_code = page + 64;
    memcpy(inline_code, inline_smc, sizeof(inline_smc));
    __builtin___clear_cache(
        (char *)inline_code,
        (char *)inline_code + sizeof(inline_smc));
    if (call_jit(inline_code) != 2 || call_jit(inline_code) != 2) {
        return 4;
    }

    // Decode must not reject bytes that a preceding inline store will turn
    // into a valid instruction. These are used by unpackers and patchers, not
    // just by JITs that rewrite immediates.
    static const uint8_t invalid_to_ret[] = {
        0xC6, 0x05, 0x05, 0x00, 0x00, 0x00, 0xC3, // mov byte [rip+5], 0xc3
        0xB8, 0x2A, 0x00, 0x00, 0x00,             // mov eax, 42
        0x0F, 0x0C,                               // invalid -> ret
    };
    static const uint8_t unsupported_to_ret[] = {
        0xC6, 0x05, 0x05, 0x00, 0x00, 0x00, 0xC3, // mov byte [rip+5], 0xc3
        0xB8, 0x2A, 0x00, 0x00, 0x00,             // mov eax, 42
        0x62, 0xF1, 0x7C, 0x48, 0x58, 0xC0,       // unsupported vaddps -> ret
    };
    static const uint8_t length_change[] = {
        0x66, 0xC7, 0x05, 0x00, 0x00, 0x00, 0x00, // mov word [rip], 0x03eb
        0xEB, 0x03,
        0xB8, 0x01, 0x00, 0x00, 0x00, // patched to jmp +3
        0xB8, 0x02, 0x00, 0x00, 0x00, // mov eax, 2
        0xC3,
    };
    static const uint8_t self_overwrite[] = {
        0xC6, 0x05, 0xF9, 0xFF, 0xFF, 0xFF, 0xC3, // mov byte [rip-7], 0xc3
        0xB8, 0x2A, 0x00, 0x00, 0x00,             // mov eax, 42
        0xC3,
    };
    uint8_t *mutation_code = page + 96;
    memcpy(mutation_code, invalid_to_ret, sizeof(invalid_to_ret));
    __builtin___clear_cache(
        (char *)mutation_code,
        (char *)mutation_code + sizeof(invalid_to_ret));
    if (call_jit(mutation_code) != 42) {
        return 30;
    }
    memcpy(mutation_code, unsupported_to_ret, sizeof(unsupported_to_ret));
    __builtin___clear_cache(
        (char *)mutation_code,
        (char *)mutation_code + sizeof(unsupported_to_ret));
    if (call_jit(mutation_code) != 42) {
        return 33;
    }
    memcpy(mutation_code, length_change, sizeof(length_change));
    __builtin___clear_cache(
        (char *)mutation_code,
        (char *)mutation_code + sizeof(length_change));
    if (call_jit(mutation_code) != 2) {
        return 31;
    }
    memcpy(mutation_code, self_overwrite, sizeof(self_overwrite));
    __builtin___clear_cache(
        (char *)mutation_code,
        (char *)mutation_code + sizeof(self_overwrite));
    if (call_jit(mutation_code) != 42) {
        return 32;
    }

    // Repeatedly rewrite and execute several entries sharing one code page.
    // This is both a correctness stressor and the baseline for amortizing one
    // protection fault over a complete JIT emission phase.
    for (unsigned slot = 0; slot < 8; ++slot) {
        emit_return_constant(page + 128 + slot * 16, slot);
    }
    for (unsigned iteration = 1; iteration <= 64; ++iteration) {
        for (unsigned slot = 0; slot < 8; ++slot) {
            uint8_t *code = page + 128 + slot * 16;
            uint32_t value = iteration * 100 + slot;
            memcpy(&code[1], &value, sizeof(value));
        }
        __builtin___clear_cache((char *)page + 128, (char *)page + 256);
        for (unsigned slot = 0; slot < 8; ++slot) {
            if (call_jit(page + 128 + slot * 16) != (int)(iteration * 100 + slot)) {
                return 5;
            }
        }
    }

    // One unaligned vector store crosses two independently protected code
    // pages. The first fault must not lose the second half of the write, and
    // the second page fault must resume the same guest instruction precisely.
    uint8_t *second_code = page + page_size + 64;
    emit_return_constant(second_code, 77);
    if (call_jit(page + 128) != 6400 || call_jit(second_code) != 77) {
        return 6;
    }
    _Alignas(16) uint8_t vector_pattern[16];
    for (unsigned index = 0; index < sizeof(vector_pattern); ++index) {
        vector_pattern[index] = (uint8_t)(0xA0 + index);
    }
    uint8_t *cross_page = page + page_size - 8;
    __asm__ volatile(
        "movdqu (%1), %%xmm0\n\t"
        "movdqu %%xmm0, (%0)"
        :
        : "r"(cross_page), "r"(vector_pattern)
        : "xmm0", "memory");
    if (memcmp(cross_page, vector_pattern, sizeof(vector_pattern)) != 0
        || call_jit(page + 128) != 6400
        || call_jit(second_code) != 77) {
        return 7;
    }

    // Locked RMW must replay once without duplicating the update.
    uint8_t *rmw_byte = page + 300;
    *rmw_byte = 5;
    if (call_jit(page + 128) != 6400) {
        return 8;
    }
    uint8_t addend = 3;
    __asm__ volatile(
        "lock xaddb %0, (%1)"
        : "+q"(addend)
        : "r"(rmw_byte)
        : "cc", "memory");
    if (addend != 5 || *rmw_byte != 8) {
        return 9;
    }

    // REP writes many times after one protection fault. Partial progress and
    // the architectural pointer/count updates must survive fault recovery.
    uint8_t *rep_start = page + 320;
    memset(rep_start, 0, 32);
    if (call_jit(page + 128) != 6400) {
        return 10;
    }
    uint8_t *rep_cursor = rep_start;
    size_t rep_count = 32;
    __asm__ volatile(
        "cld\n\t"
        "rep stosb"
        : "+D"(rep_cursor), "+c"(rep_count)
        : "a"(0x5A)
        : "cc", "memory");
    for (unsigned index = 0; index < 32; ++index) {
        if (rep_start[index] != 0x5A) {
            return 11;
        }
    }
    if (rep_cursor != rep_start + 32 || rep_count != 0) {
        return 12;
    }

    // MOVS crosses from one protected code page into the next. A fault on the
    // second page must retain the first-page progress instead of restarting
    // with stale RSI/RDI/RCX.
    if (call_jit(page + 128) != 6400 || call_jit(second_code) != 77) {
        return 13;
    }
    uint8_t movs_source[32];
    for (unsigned index = 0; index < sizeof(movs_source); ++index) {
        movs_source[index] = (uint8_t)(0x40 + index);
    }
    uint8_t *movs_src = movs_source;
    uint8_t *movs_dst = page + page_size - 16;
    uint8_t *movs_cursor = movs_dst;
    size_t movs_count = sizeof(movs_source);
    __asm__ volatile(
        "cld\n\t"
        "rep movsb"
        : "+S"(movs_src), "+D"(movs_cursor), "+c"(movs_count)
        :
        : "cc", "memory");
    if (memcmp(movs_dst, movs_source, sizeof(movs_source)) != 0
        || movs_src != movs_source + sizeof(movs_source)
        || movs_cursor != movs_dst + sizeof(movs_source)
        || movs_count != 0) {
        return 14;
    }

    // The executor owns the cached entry while a second guest thread performs
    // each write. Release/acquire phases make stale execution deterministic.
    uint8_t *thread_code = mmap(
        NULL,
        page_size,
        PROT_READ | PROT_WRITE | PROT_EXEC,
        MAP_PRIVATE | MAP_ANONYMOUS,
        -1,
        0);
    if (thread_code == MAP_FAILED) {
        return 15;
    }
    emit_return_constant(thread_code, 0);
    if (call_jit(thread_code) != 0) {
        return 16;
    }
    struct SmcThreadCase threaded = {
        .code = thread_code,
        .phase = 0,
    };
    pthread_t writer_thread;
    if (pthread_create(&writer_thread, NULL, smc_writer, &threaded) != 0) {
        return 17;
    }
    int threaded_ok = 1;
    for (unsigned value = 1; value <= 32; ++value) {
        if (call_jit(thread_code) != (int)(value - 1)) {
            threaded_ok = 0;
        }
        atomic_store_explicit(&threaded.phase, value * 2 - 1, memory_order_release);
        wait_for_phase(&threaded.phase, value * 2);
        serialize_code_stream();
        if (call_jit(thread_code) != (int)value) {
            threaded_ok = 0;
        }
    }
    if (pthread_join(writer_thread, NULL) != 0 || !threaded_ok) {
        return 18;
    }
    if (munmap(thread_code, page_size) != 0) {
        return 19;
    }

    return munmap(page, page_size * 2) == 0 ? 0 : 20;
}

static int test_trap_flag(void) {
    struct sigaction action = {
        .sa_sigaction = on_trap,
        .sa_flags = SA_SIGINFO,
    };
    sigemptyset(&action.sa_mask);
    if (sigaction(SIGTRAP, &action, NULL) != 0) {
        return 1;
    }

    for (unsigned iteration = 0; iteration < 32; ++iteration) {
        uintptr_t expected_rip;
        unsigned marker;
        trap_count = 0;
        trap_si_code = 0;
        trap_rip = 0;
        __asm__ volatile(
            "leaq 1f(%%rip), %0\n\t"
            "pushfq\n\t"
            "orq $0x100, (%%rsp)\n\t"
            "popfq\n\t"
            "nop\n\t"
            "1:\n\t"
            "movl $7, %1\n\t"
            : "=&r"(expected_rip), "=r"(marker)
            :
            : "cc", "memory");
        if (marker != 7 || trap_count != 1 || trap_rip != expected_rip) {
            fprintf(
                stderr,
                "trap-flag set mismatch: iteration=%u marker=%u count=%d rip=%#lx expected=%#lx\n",
                iteration,
                marker,
                (int)trap_count,
                (unsigned long)trap_rip,
                (unsigned long)expected_rip);
            return 2;
        }
    }

    if (trap_si_code != TRAP_BRKPT
        && trap_si_code != TRAP_TRACE
        && trap_si_code != SI_KERNEL) {
        fprintf(
            stderr,
            "trap-flag si_code mismatch: %d\n",
            (int)trap_si_code);
        return 3;
    }

    // TF is sampled before an instruction. If POPF clears TF while executing
    // under TF, that POPF still completes with #DB, but the following NOP must
    // not trap. The first stack word is prepared before TF is enabled so the
    // clearing POPF can be the immediately following instruction.
    uintptr_t expected_rip;
    unsigned marker;
    trap_count = 0;
    trap_si_code = 0;
    trap_rip = 0;
    __asm__ volatile(
        "leaq 1f(%%rip), %0\n\t"
        "pushfq\n\t"
        "andq $-257, (%%rsp)\n\t"
        "pushfq\n\t"
        "orq $0x100, (%%rsp)\n\t"
        "popfq\n\t"
        "popfq\n\t"
        "1:\n\t"
        "nop\n\t"
        "movl $9, %1\n\t"
        : "=&r"(expected_rip), "=r"(marker)
        :
        : "cc", "memory");
    if (marker != 9 || trap_count != 1 || trap_rip != expected_rip) {
        fprintf(
            stderr,
            "trap-flag clear mismatch: marker=%u count=%d rip=%#lx expected=%#lx\n",
            marker,
            (int)trap_count,
            (unsigned long)trap_rip,
            (unsigned long)expected_rip);
        return 4;
    }

    // A taken branch completes before #DB, so the delivered RIP is its target.
    trap_count = 0;
    trap_rip = 0;
    __asm__ volatile(
        "leaq 1f(%%rip), %0\n\t"
        "pushfq\n\t"
        "orq $0x100, (%%rsp)\n\t"
        "popfq\n\t"
        "jmp 1f\n\t"
        "ud2\n\t"
        "1:\n\t"
        "movl $11, %1"
        : "=&r"(expected_rip), "=r"(marker)
        :
        : "cc", "memory");
    if (marker != 11 || trap_count != 1 || trap_rip != expected_rip) {
        return 5;
    }

    // CALL is also retired before #DB; the reported RIP is the callee entry.
    trap_count = 0;
    trap_rip = 0;
    __asm__ volatile(
        "leaq 1f(%%rip), %0\n\t"
        "pushfq\n\t"
        "orq $0x100, (%%rsp)\n\t"
        "popfq\n\t"
        "call 1f\n\t"
        "jmp 2f\n\t"
        "1:\n\t"
        "movl $13, %1\n\t"
        "ret\n\t"
        "2:"
        : "=&r"(expected_rip), "=r"(marker)
        :
        : "cc", "memory");
    if (marker != 13 || trap_count != 1 || trap_rip != expected_rip) {
        return 6;
    }

    // A faulting instruction has not retired, so SIGSEGV precedes #DB. After
    // the handler fixes the mapping, the retried store completes and then
    // raises exactly one trace trap at the following instruction.
    fault_page_size = (size_t)sysconf(_SC_PAGESIZE);
    fault_page = mmap(
        NULL,
        fault_page_size,
        PROT_READ | PROT_WRITE,
        MAP_PRIVATE | MAP_ANONYMOUS,
        -1,
        0);
    if (fault_page == MAP_FAILED || mprotect(fault_page, fault_page_size, PROT_NONE) != 0) {
        return 7;
    }
    struct sigaction fault_action = {
        .sa_sigaction = on_fault,
        .sa_flags = SA_SIGINFO,
    };
    struct sigaction old_fault_action;
    sigemptyset(&fault_action.sa_mask);
    if (sigaction(SIGSEGV, &fault_action, &old_fault_action) != 0) {
        return 8;
    }
    fault_count = 0;
    trap_count = 0;
    trap_rip = 0;
    __asm__ volatile(
        "leaq 1f(%%rip), %0\n\t"
        "pushfq\n\t"
        "orq $0x100, (%%rsp)\n\t"
        "popfq\n\t"
        "movb $0x5A, (%2)\n\t"
        "1:\n\t"
        "movl $15, %1"
        : "=&r"(expected_rip), "=r"(marker)
        : "r"(fault_page)
        : "cc", "memory");
    int fault_ok = marker == 15
        && fault_count == 1
        && trap_count == 1
        && trap_rip == expected_rip
        && *(volatile uint8_t *)fault_page == 0x5A;
    if (sigaction(SIGSEGV, &old_fault_action, NULL) != 0
        || munmap(fault_page, fault_page_size) != 0) {
        return 9;
    }
    fault_page = NULL;
    if (!fault_ok) {
        return 10;
    }
    return 0;
}

int main(int argc, char **argv) {
    int status = 1;
    if (argc == 2 && strcmp(argv[1], "threads") == 0) {
        status = test_threads();
    } else if (argc == 2 && strcmp(argv[1], "signal-main") == 0) {
        status = test_main_signal(0);
    } else if (argc == 2 && strcmp(argv[1], "signal-altstack") == 0) {
        status = test_main_signal(1);
    } else if (argc == 2 && strcmp(argv[1], "signal-thread") == 0) {
        status = test_thread_signal(0, 0);
    } else if (argc == 2 && strcmp(argv[1], "signal-concurrent") == 0) {
        status = test_thread_signal(1, 0);
    } else if (argc == 2 && strcmp(argv[1], "signal-inherit-altstack") == 0) {
        status = test_thread_signal(1, 1);
    } else if (argc == 2 && strcmp(argv[1], "memory") == 0) {
        status = test_memory();
    } else if (argc == 2 && strcmp(argv[1], "process") == 0) {
        status = test_process();
    } else if (argc == 2 && strcmp(argv[1], "smc") == 0) {
        status = test_smc();
    } else if (argc == 2 && strcmp(argv[1], "smc-alias") == 0) {
        status = test_smc_alias();
    } else if (argc == 2 && strcmp(argv[1], "trap-flag") == 0) {
        status = test_trap_flag();
    } else {
        fputs(
            "usage: linux-compat threads|signal-main|signal-altstack|signal-thread|"
            "signal-concurrent|signal-inherit-altstack|memory|process|smc|smc-alias|"
            "trap-flag\n",
            stderr);
        return 2;
    }

    if (status == 0) {
        puts("linux-runtime-ok");
    }
    return status;
}
