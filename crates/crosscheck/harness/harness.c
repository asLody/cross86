/*
 * crosscheck reference harness — x86-64 native instruction executor.
 *
 * Reads TestRequest from stdin, executes the instruction on real x86-64 hardware,
 * captures resulting CPU state, writes TestResponse to stdout.
 *
 * Works on: macOS x86-64 (native or Rosetta 2), Linux x86-64.
 *
 * Build:
 *   macOS:  clang -O2 -o harness harness.c
 *   Linux:  gcc -O2 -o harness harness.c
 */

#define _GNU_SOURCE
#include <errno.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/wait.h>
#include <unistd.h>

#if defined(__x86_64__) || defined(__i386__)
#include <cpuid.h>
#endif

#ifdef __APPLE__
#include <sys/sysctl.h>
#include <sys/ucontext.h>
#define ASM_SYM(name) "_" name
#else
#include <ucontext.h>
#define ASM_SYM(name) name
#endif

/* Protocol constants — must match state.rs exactly. */
#define GPR_COUNT    16
#define MAX_CODE_LEN 1024
#define MEM_PAGE_SIZE 4096
#define MAX_HOST_PAGE_SIZE 65536
#define MAX_MEM_BYTES (MAX_HOST_PAGE_SIZE * 2)
#define GUEST_CODE_RIP 0x500020000000ULL

#define MEM_LAYOUT_NONE 0
#define MEM_LAYOUT_READ_WRITE 1
#define MEM_LAYOUT_READ_WRITE_THEN_READ_ONLY 2

#define GUEST_MODE_X86_64 0
#define GUEST_MODE_X86    1
#define FP_REGISTER_FORMAT_X87 0
#define FP_REGISTER_FORMAT_MMX 1
#define VECTOR_REG_COUNT 16
#define VECTOR_REG_SIZE 16
#define X87_STACK_SLOTS 8
#define MEM_CANARY_FILL 0xA5

/* Fixed addresses — must match generate.rs exactly. */
#define STACK_BASE_ADDR  0x500000000000ULL
#define STACK_SIZE       0x10000       /* 64 KB */
#define STACK_SIGNAL_SCRATCH_SIZE 0x10000
#define STACK_MAP_SIZE   (STACK_SIZE + STACK_SIGNAL_SCRATCH_SIZE)

#define REQ_HEADER_SIZE (1 + GPR_COUNT * 8 + 8 + 2 + 2 + 4 + 8 + 8 + X87_STACK_SLOTS * 8 + 1 + 1 + 1 + VECTOR_REG_COUNT * VECTOR_REG_SIZE + VECTOR_REG_COUNT * VECTOR_REG_SIZE + MAX_CODE_LEN + 2 + MAX_CODE_LEN + MAX_CODE_LEN + 8 + 4 + 1)
#define STACK_WINDOW_SIZE 4096
#define RESP_HEADER_SIZE (GPR_COUNT * 8 + 8 + 2 + 2 + 4 + 8 + 8 + X87_STACK_SLOTS * 8 + 1 + 1 + VECTOR_REG_COUNT * VECTOR_REG_SIZE + VECTOR_REG_COUNT * VECTOR_REG_SIZE + 1 + 1 + 1 + 1 + 1 + 2 + 8 + 8 + 8 + 4)
#define PROTOCOL_CAP_FORKSERVER 1

typedef struct __attribute__((aligned(16))) FxSaveArea {
    uint16_t fcw;
    uint16_t fsw;
    uint8_t ftw;
    uint8_t reserved0;
    uint16_t fop;
    uint64_t fip;
    uint64_t fdp;
    uint32_t mxcsr;
    uint32_t mxcsr_mask;
    uint8_t st_mm[8][16];
    uint8_t xmm[VECTOR_REG_COUNT][VECTOR_REG_SIZE];
    uint8_t reserved1[96];
} FxSaveArea;

typedef struct __attribute__((aligned(64))) XSaveArea {
    FxSaveArea legacy;
    uint64_t xstate_bv;
    uint64_t xcomp_bv;
    uint8_t reserved[48];
    uint8_t ymm_hi[VECTOR_REG_COUNT][VECTOR_REG_SIZE];
} XSaveArea;

struct extFloat80Mem {
    uint64_t signif;
    uint16_t signExp;
} __attribute__((packed));

/* Feature bits returned by --features. Must match crosscheck/src/features.rs. */
#define FEATURE_POPCNT (1ULL << 0)
#define FEATURE_LZCNT  (1ULL << 1)
#define FEATURE_BMI1   (1ULL << 2)
#define FEATURE_SSE42  (1ULL << 3)
#define FEATURE_ADX         (1ULL << 4)
#define FEATURE_PREFETCHW   (1ULL << 5)
#define FEATURE_PREFETCHWT1 (1ULL << 6)
#define FEATURE_CLFLUSHOPT  (1ULL << 7)
#define FEATURE_CLWB        (1ULL << 8)
#define FEATURE_CET_IBT     (1ULL << 9)
#define FEATURE_BMI2        (1ULL << 10)
#define FEATURE_MOVBE       (1ULL << 11)
#define FEATURE_XGETBV      (1ULL << 12)
#define FEATURE_RDPID       (1ULL << 13)
#define FEATURE_FSGSBASE    (1ULL << 14)
#define FEATURE_WAITPKG     (1ULL << 15)
#define FEATURE_PCLMULQDQ   (1ULL << 16)
#define FEATURE_AES         (1ULL << 17)
#define FEATURE_SHA         (1ULL << 18)
#define FEATURE_AVX         (1ULL << 19)
#define FEATURE_SSE4A       (1ULL << 20)
#define FEATURE_3DNOW       (1ULL << 21)
#define FEATURE_FMA3        (1ULL << 22)
#define FEATURE_F16C        (1ULL << 23)

#define XSTATE_X87      (1ULL << 0)
#define XSTATE_SSE      (1ULL << 1)
#define XSTATE_YMM      (1ULL << 2)
#define XSTATE_MASK_FX  (XSTATE_X87 | XSTATE_SSE)
#define XSTATE_MASK_AVX (XSTATE_MASK_FX | XSTATE_YMM)

/* Code page: RWX page at fixed address where we copy instruction + INT3. */
static uint8_t *code_page;
/* Stack region at fixed address for test instructions. */
static uint8_t *stack_region;

/* Saved harness RSP — we need our own stack back after execution. */
static uint64_t saved_harness_rsp;

/* Test state passed between execute and signal handler. */
static struct {
    uint64_t gpr[GPR_COUNT];  /* RAX,RCX,RDX,RBX,RSP,RBP,RSI,RDI,R8..R15 */
    uint64_t rflags;
    uint16_t fp_status;
    uint16_t fp_control;
    uint32_t mxcsr;
    uint64_t fs_base;
    uint64_t gs_base;
    uint64_t x87_stack[X87_STACK_SLOTS];
    uint8_t  x87_top;
    uint8_t  x87_tag_abridged;
    uint8_t  xmm[VECTOR_REG_COUNT][VECTOR_REG_SIZE];
    uint8_t  ymm_hi[VECTOR_REG_COUNT][VECTOR_REG_SIZE];
    uint8_t  faulted;
    uint8_t  fault_signal;
    uint8_t  fault_generated;
    uint8_t  fault_trap;
    uint8_t  fault_si_code;
    uint16_t fault_error_code;
    uint64_t final_rip;
    uint64_t fault_rip;
    uint64_t fault_addr;
} result;

/* Last architecturally retired guest state. */
static uint8_t guest_sigtrap_ends[MAX_CODE_LEN];
static uint8_t instruction_starts[MAX_CODE_LEN];
static uint64_t retired_gpr[GPR_COUNT];
static uint64_t retired_rflags;
static uint16_t retired_fp_status;
static uint16_t retired_fp_control;
static uint32_t retired_mxcsr;
static uint64_t retired_fs_base;
static uint64_t retired_gs_base;
static uint8_t retired_x87_ftw;
static uint8_t retired_x87_st_mm[8][16];
static uint64_t retired_x87_stack[X87_STACK_SLOTS];
static uint8_t retired_x87_top;
static uint8_t retired_x87_tag_abridged;
static uint8_t retired_xmm[VECTOR_REG_COUNT][VECTOR_REG_SIZE];
static uint8_t retired_ymm_hi[VECTOR_REG_COUNT][VECTOR_REG_SIZE];
static uint64_t retired_rip;
static uint64_t current_step_guest_rip;
static uint16_t test_code_len;
static uint8_t test_fp_register_format;

enum {
    STEP_STOP_NONE = 0,
    STEP_STOP_ADVANCE = 1,
    STEP_STOP_COMPLETE = 2,
    STEP_STOP_FETCH_FAULT = 3,
    STEP_STOP_FAULT = 4,
};

static volatile sig_atomic_t step_stop_kind;
static uint8_t step_fault_signal;
static uint8_t step_fault_si_code;
static uint64_t step_fault_rip;
static uint64_t step_fault_addr;
static uint64_t resumed_gpr[GPR_COUNT];
static uint64_t resumed_rflags;
static uint16_t resumed_fp_status;
static uint16_t resumed_fp_control;
static uint32_t resumed_mxcsr;
static uint64_t resumed_fs_base;
static uint64_t resumed_gs_base;
static uint8_t resumed_x87_ftw;
static uint8_t resumed_x87_st_mm[8][16];
static uint64_t resumed_x87_stack[X87_STACK_SLOTS];
static uint8_t resumed_x87_top;
static uint8_t resumed_x87_tag_abridged;
static uint8_t resumed_xmm[VECTOR_REG_COUNT][VECTOR_REG_SIZE];
static uint8_t resumed_ymm_hi[VECTOR_REG_COUNT][VECTOR_REG_SIZE];
static uint64_t resumed_guest_rsp;
static uint64_t resumed_guest_rip;
static uint32_t resumed_mxcsr_from_signal;
static uint8_t resumed_mxcsr_from_signal_valid;
static XSaveArea saved_host_fp_state;
static XSaveArea test_fp_state;
static XSaveArea resumed_fp_state;

/* Memory region for test cases with memory operands. */
static uint8_t *mem_region;
uint8_t harness_has_fsgsbase;
static uint8_t harness_has_avx;
static uint32_t xsave_mask_lo;
static uint32_t xsave_mask_hi;
static uint64_t mem_region_base;
static uint32_t mem_region_len;
static uint32_t mem_region_observe_len;

static size_t observed_mem_len(size_t requested_len) {
    size_t page = MEM_PAGE_SIZE;
    size_t rounded = (requested_len + page - 1) / page * page;
    if (rounded > MAX_MEM_BYTES) {
        return 0;
    }
    return rounded;
}

static const char *detect_runtime_kind(void) {
#ifdef __APPLE__
    int translated = 0;
    size_t size = sizeof(translated);
    if (sysctlbyname("sysctl.proc_translated", &translated, &size, NULL, 0) == 0 && translated == 1) {
        return "rosetta2";
    }
#endif
    return "native";
}

static uint64_t read_xcr0(void) {
    uint32_t eax = 0;
    uint32_t edx = 0;
    __asm__ volatile(
        "xgetbv"
        : "=a"(eax), "=d"(edx)
        : "c"(0)
        : "cc"
    );
    return ((uint64_t)edx << 32) | eax;
}

static uint64_t detect_feature_mask(void) {
    uint64_t mask = 0;

#if defined(__x86_64__) || defined(__i386__)
    unsigned eax = 0, ebx = 0, ecx = 0, edx = 0;
    unsigned max_basic = __get_cpuid_max(0, NULL);
    if (max_basic >= 1 && __get_cpuid(1, &eax, &ebx, &ecx, &edx)) {
        if (ecx & (1u << 1)) mask |= FEATURE_PCLMULQDQ;
        if (ecx & (1u << 23)) mask |= FEATURE_POPCNT;
        if (ecx & (1u << 20)) mask |= FEATURE_SSE42;
        if (ecx & (1u << 22)) mask |= FEATURE_MOVBE;
        if (ecx & (1u << 25)) mask |= FEATURE_AES;
        if (ecx & (1u << 27)) mask |= FEATURE_XGETBV;
        if ((ecx & (1u << 27)) && (ecx & (1u << 28))) {
            uint64_t xcr0 = read_xcr0();
            if ((xcr0 & XSTATE_MASK_AVX) == XSTATE_MASK_AVX) {
                mask |= FEATURE_AVX;
                if (ecx & (1u << 12)) mask |= FEATURE_FMA3;
                if (ecx & (1u << 29)) mask |= FEATURE_F16C;
            }
        }
    }

    if (max_basic >= 7 && __get_cpuid_count(7, 0, &eax, &ebx, &ecx, &edx)) {
        if (ebx & (1u << 0)) mask |= FEATURE_FSGSBASE;
        if (ebx & (1u << 3)) mask |= FEATURE_BMI1;
        if (ebx & (1u << 8)) mask |= FEATURE_BMI2;
        if (ebx & (1u << 19)) mask |= FEATURE_ADX;
        if (ebx & (1u << 23)) mask |= FEATURE_CLFLUSHOPT;
        if (ebx & (1u << 24)) mask |= FEATURE_CLWB;
        if (ecx & (1u << 0)) mask |= FEATURE_PREFETCHWT1;
        if (ecx & (1u << 5)) mask |= FEATURE_WAITPKG;
        if (ecx & (1u << 22)) mask |= FEATURE_RDPID;
        if (ebx & (1u << 29)) mask |= FEATURE_SHA;
        if (edx & (1u << 20)) mask |= FEATURE_CET_IBT;
    }

    unsigned max_ext = __get_cpuid_max(0x80000000u, NULL);
    if (max_ext >= 0x80000001u && __get_cpuid(0x80000001u, &eax, &ebx, &ecx, &edx)) {
        if (ecx & (1u << 5)) mask |= FEATURE_LZCNT;
        if (ecx & (1u << 6)) mask |= FEATURE_SSE4A;
        if (ecx & (1u << 8)) mask |= FEATURE_PREFETCHW;
        if (edx & (1u << 31)) mask |= FEATURE_3DNOW;
    }
#endif

    return mask;
}

static uint64_t roundtrip_requested_rflags(uint64_t requested) {
    uint64_t original = 0;
    uint64_t observed = 0;
    __asm__ volatile(
        "pushfq\n\t"
        "popq %[original]\n\t"
        "pushq %[requested]\n\t"
        "popfq\n\t"
        "pushfq\n\t"
        "popq %[observed]\n\t"
        "pushq %[original]\n\t"
        "popfq\n\t"
        : [original] "=&r"(original),
          [observed] "=&r"(observed)
        : [requested] "r"(requested)
        : "cc", "memory"
    );
    return observed;
}

static uint32_t roundtrip_requested_mxcsr(uint32_t requested) {
    uint32_t original = 0;
    uint32_t observed = 0;
    __asm__ volatile(
        "stmxcsr %[original]\n\t"
        "ldmxcsr %[requested]\n\t"
        "stmxcsr %[observed]\n\t"
        "ldmxcsr %[original]\n\t"
        : [original] "=m"(original),
          [observed] "=m"(observed)
        : [requested] "m"(requested)
        : "memory"
    );
    return observed;
}

/* ------------------------------------------------------------------ */
/* Platform-specific ucontext register access                         */
/* ------------------------------------------------------------------ */

#ifdef __APPLE__
#define UC_GPR(uc, idx) ((uc)->uc_mcontext->__ss.__r##idx)
#define UC_RAX(uc) ((uc)->uc_mcontext->__ss.__rax)
#define UC_RCX(uc) ((uc)->uc_mcontext->__ss.__rcx)
#define UC_RDX(uc) ((uc)->uc_mcontext->__ss.__rdx)
#define UC_RBX(uc) ((uc)->uc_mcontext->__ss.__rbx)
#define UC_RSP(uc) ((uc)->uc_mcontext->__ss.__rsp)
#define UC_RBP(uc) ((uc)->uc_mcontext->__ss.__rbp)
#define UC_RSI(uc) ((uc)->uc_mcontext->__ss.__rsi)
#define UC_RDI(uc) ((uc)->uc_mcontext->__ss.__rdi)
#define UC_R8(uc)  ((uc)->uc_mcontext->__ss.__r8)
#define UC_R9(uc)  ((uc)->uc_mcontext->__ss.__r9)
#define UC_R10(uc) ((uc)->uc_mcontext->__ss.__r10)
#define UC_R11(uc) ((uc)->uc_mcontext->__ss.__r11)
#define UC_R12(uc) ((uc)->uc_mcontext->__ss.__r12)
#define UC_R13(uc) ((uc)->uc_mcontext->__ss.__r13)
#define UC_R14(uc) ((uc)->uc_mcontext->__ss.__r14)
#define UC_R15(uc) ((uc)->uc_mcontext->__ss.__r15)
#define UC_RFL(uc) ((uc)->uc_mcontext->__ss.__rflags)
#define UC_RIP(uc) ((uc)->uc_mcontext->__ss.__rip)
#else /* Linux */
#define UC_RAX(uc) ((uc)->uc_mcontext.gregs[REG_RAX])
#define UC_RCX(uc) ((uc)->uc_mcontext.gregs[REG_RCX])
#define UC_RDX(uc) ((uc)->uc_mcontext.gregs[REG_RDX])
#define UC_RBX(uc) ((uc)->uc_mcontext.gregs[REG_RBX])
#define UC_RSP(uc) ((uc)->uc_mcontext.gregs[REG_RSP])
#define UC_RBP(uc) ((uc)->uc_mcontext.gregs[REG_RBP])
#define UC_RSI(uc) ((uc)->uc_mcontext.gregs[REG_RSI])
#define UC_RDI(uc) ((uc)->uc_mcontext.gregs[REG_RDI])
#define UC_R8(uc)  ((uc)->uc_mcontext.gregs[REG_R8])
#define UC_R9(uc)  ((uc)->uc_mcontext.gregs[REG_R9])
#define UC_R10(uc) ((uc)->uc_mcontext.gregs[REG_R10])
#define UC_R11(uc) ((uc)->uc_mcontext.gregs[REG_R11])
#define UC_R12(uc) ((uc)->uc_mcontext.gregs[REG_R12])
#define UC_R13(uc) ((uc)->uc_mcontext.gregs[REG_R13])
#define UC_R14(uc) ((uc)->uc_mcontext.gregs[REG_R14])
#define UC_R15(uc) ((uc)->uc_mcontext.gregs[REG_R15])
#define UC_RFL(uc) ((uc)->uc_mcontext.gregs[REG_EFL])
#define UC_RIP(uc) ((uc)->uc_mcontext.gregs[REG_RIP])
#endif
#define RESUME_RFLAGS_CLEAR_MASK (0x100ULL | 0x4000ULL | 0x10000ULL | 0x40000ULL)

static void save_snapshot_from_uc(uint64_t gpr_out[GPR_COUNT], uint64_t *rflags_out,
                                 ucontext_t *uc) {
    gpr_out[0]  = UC_RAX(uc);
    gpr_out[1]  = UC_RCX(uc);
    gpr_out[2]  = UC_RDX(uc);
    gpr_out[3]  = UC_RBX(uc);
    gpr_out[4]  = UC_RSP(uc);
    gpr_out[5]  = UC_RBP(uc);
    gpr_out[6]  = UC_RSI(uc);
    gpr_out[7]  = UC_RDI(uc);
    gpr_out[8]  = UC_R8(uc);
    gpr_out[9]  = UC_R9(uc);
    gpr_out[10] = UC_R10(uc);
    gpr_out[11] = UC_R11(uc);
    gpr_out[12] = UC_R12(uc);
    gpr_out[13] = UC_R13(uc);
    gpr_out[14] = UC_R14(uc);
    gpr_out[15] = UC_R15(uc);
    *rflags_out = UC_RFL(uc);
}

#ifndef __APPLE__
static void capture_mxcsr_from_uc(ucontext_t *uc) {
    struct _libc_fpstate *fp = uc->uc_mcontext.fpregs;
    if (fp == NULL) {
        resumed_mxcsr_from_signal_valid = 0;
        return;
    }
    resumed_mxcsr_from_signal = fp->mxcsr;
    resumed_mxcsr_from_signal_valid = 1;
}
#else
static void capture_mxcsr_from_uc(ucontext_t *uc) {
    (void)uc;
    resumed_mxcsr_from_signal_valid = 0;
}
#endif

static void commit_resumed_guest_state(void) {
    memcpy(retired_gpr, resumed_gpr, sizeof(retired_gpr));
    retired_gpr[4] = resumed_guest_rsp;
    retired_rflags = resumed_rflags & ~0x100ULL;
    retired_fp_status = resumed_fp_status;
    retired_fp_control = resumed_fp_control;
    retired_x87_ftw = resumed_x87_ftw;
    memcpy(retired_x87_st_mm, resumed_x87_st_mm, sizeof(retired_x87_st_mm));
    memcpy(retired_x87_stack, resumed_x87_stack, sizeof(retired_x87_stack));
    retired_x87_top = resumed_x87_top;
    retired_x87_tag_abridged = resumed_x87_tag_abridged;
    retired_mxcsr = resumed_mxcsr;
    retired_fs_base = resumed_fs_base;
    retired_gs_base = resumed_gs_base;
    memcpy(retired_xmm, resumed_xmm, sizeof(retired_xmm));
    memcpy(retired_ymm_hi, resumed_ymm_hi, sizeof(retired_ymm_hi));
    retired_rip = resumed_guest_rip;
}

static void copy_retired_to_result(void) {
    memcpy(result.gpr, retired_gpr, sizeof(retired_gpr));
    result.rflags = retired_rflags;
    result.fp_status = retired_fp_status;
    result.fp_control = retired_fp_control;
    result.mxcsr = retired_mxcsr;
    result.fs_base = retired_fs_base;
    result.gs_base = retired_gs_base;
    memcpy(result.x87_stack, retired_x87_stack, sizeof(result.x87_stack));
    result.x87_top = retired_x87_top;
    result.x87_tag_abridged = retired_x87_tag_abridged;
    memcpy(result.xmm, retired_xmm, sizeof(result.xmm));
    memcpy(result.ymm_hi, retired_ymm_hi, sizeof(result.ymm_hi));
    result.final_rip = retired_rip;
}

static void finish_completed_result(void) {
    copy_retired_to_result();
    result.faulted = 0;
    result.fault_signal = 0;
    result.fault_generated = 0;
    result.fault_trap = 0;
    result.fault_si_code = 0;
    result.fault_error_code = 0;
    result.fault_rip = 0;
    result.fault_addr = 0;
}

static void finish_fault_result(uint8_t signal, uint8_t si_code, uint64_t fault_rip, uint64_t fault_addr) {
    copy_retired_to_result();
    result.faulted = 1;
    result.fault_signal = signal;
    result.fault_generated = 0;
    result.fault_trap = 0;
    result.fault_si_code = si_code;
    result.fault_error_code = 0;
    result.fault_rip = fault_rip;
    result.fault_addr = fault_addr;
}

static uint8_t normalize_fault_signal(int sig, siginfo_t *info) {
#ifdef __APPLE__
    if (sig == SIGBUS && info != NULL && info->si_code != BUS_ADRALN) {
        return 11;
    }
#endif
    switch (sig) {
        case SIGBUS:  return 7;
        case SIGFPE:  return 8;
        case SIGSEGV: return 11;
        case SIGTRAP: return 5;
        case SIGILL:  return 4;
        default:      return (uint8_t)sig;
    }
}

/* ------------------------------------------------------------------ */
/* Signal handler                                                     */
/* ------------------------------------------------------------------ */

/* Return address after signal handler — jumps back to after the asm block. */
static void *resume_addr;
/* Return address that skips guest register snapshot stores after signal. */
static void *resume_skip_snapshot_addr;
static uint64_t test_fs_base;
static uint64_t test_gs_base;
static uint64_t resumed_fs_base;
static uint64_t resumed_gs_base;

static int host_addr_to_code_offset(uint64_t host_addr, size_t *offset_out) {
    uint64_t code_start = (uint64_t)(uintptr_t)code_page;
    uint64_t code_end = code_start + test_code_len;
    if (host_addr < code_start || host_addr >= code_end) {
        return 0;
    }
    *offset_out = (size_t)(host_addr - code_start);
    return 1;
}

static int is_guest_software_trap_byte(uint64_t host_addr) {
    size_t offset = 0;
    return host_addr_to_code_offset(host_addr, &offset) && guest_sigtrap_ends[offset] != 0;
}

static int is_instruction_start_byte(uint64_t host_addr) {
    size_t offset = 0;
    return host_addr_to_code_offset(host_addr, &offset) && instruction_starts[offset] != 0;
}

static uint64_t host_code_to_guest_rip(uint64_t host_rip) {
    return GUEST_CODE_RIP + (host_rip - (uint64_t)(uintptr_t)code_page);
}

static void resume_after_signal(ucontext_t *uc) {
    // Clear trap/resume/alignment-control bits before we jump back into the
    // harness epilogue, otherwise a guest #AC or single-step can recursively
    // fault inside the harness itself. Preserve DF so the captured guest
    // RFLAGS snapshot stays architectural.
    UC_RFL(uc) &= ~RESUME_RFLAGS_CLEAR_MASK;
    UC_RSP(uc) = saved_harness_rsp;
    UC_RIP(uc) = (uint64_t)resume_addr;
}

static void resume_after_signal_skip_snapshot(ucontext_t *uc) {
    UC_RFL(uc) &= ~RESUME_RFLAGS_CLEAR_MASK;
    UC_RSP(uc) = saved_harness_rsp;
    UC_RIP(uc) = (uint64_t)resume_skip_snapshot_addr;
}

static void signal_handler(int sig, siginfo_t *info, void *ctx) {
    ucontext_t *uc = (ucontext_t *)ctx;
    uint64_t rip = (uint64_t)UC_RIP(uc);
    uint64_t code_start = (uint64_t)(uintptr_t)code_page;
    uint64_t code_end = code_start + test_code_len;
    uint64_t sentinel_rip = code_end + 1;
    uint64_t trap_byte = rip - 1;
    uint64_t resume_rip = (uint64_t)(uintptr_t)resume_addr;
    uint64_t resume_skip_rip = (uint64_t)(uintptr_t)resume_skip_snapshot_addr;

    step_stop_kind = STEP_STOP_FAULT;
    resumed_guest_rsp = (uint64_t)UC_RSP(uc);
    resumed_guest_rip = (rip >= code_start && rip <= code_end)
        ? host_code_to_guest_rip(rip)
        : rip;
    resumed_rflags = (uint64_t)UC_RFL(uc);
    capture_mxcsr_from_uc(uc);
    step_fault_signal = normalize_fault_signal(sig, info);
    step_fault_si_code = info != NULL ? (uint8_t)info->si_code : 0;
    step_fault_rip = resumed_guest_rip;
    step_fault_addr = info != NULL ? (uint64_t)(uintptr_t)info->si_addr : 0;

    if (sig == SIGTRAP && rip == sentinel_rip) {
        resumed_guest_rip = GUEST_CODE_RIP + test_code_len;
        step_stop_kind = STEP_STOP_COMPLETE;
        resume_after_signal(uc);
        return;
    }

    if (sig == SIGTRAP && rip > code_start && is_guest_software_trap_byte(trap_byte)) {
        resumed_guest_rip = host_code_to_guest_rip(trap_byte);
        step_fault_rip = resumed_guest_rip;
        step_fault_addr = 0;
        resume_after_signal(uc);
        return;
    }

    if ((resume_rip != 0 && rip >= resume_rip && rip < resume_rip + 0x200) ||
        (resume_skip_rip != 0 && rip >= resume_skip_rip && rip < resume_skip_rip + 0x200)) {
        save_snapshot_from_uc(resumed_gpr, &resumed_rflags, uc);
        resumed_guest_rsp = (uint64_t)UC_RSP(uc);
        resumed_guest_rip = current_step_guest_rip;
        step_fault_rip = current_step_guest_rip;
        memcpy(&resumed_fp_state, &test_fp_state, sizeof(resumed_fp_state));
        resumed_fs_base = test_fs_base;
        resumed_gs_base = test_gs_base;
        resume_after_signal_skip_snapshot(uc);
        return;
    }

    if (rip < code_start || rip > code_end) {
        resumed_guest_rip = rip;
        step_fault_signal = 11;
        step_fault_si_code = 0;
        step_fault_rip = rip;
        step_fault_addr = rip;
        step_stop_kind = STEP_STOP_FETCH_FAULT;
        resume_after_signal(uc);
        return;
    }

    resume_after_signal(uc);
}

static void install_signal_handlers(void) {
    struct sigaction sa;
    memset(&sa, 0, sizeof(sa));
    sa.sa_sigaction = signal_handler;
    sa.sa_flags = SA_SIGINFO;
    sigfillset(&sa.sa_mask);

    sigaction(SIGTRAP, &sa, NULL);
    sigaction(SIGSEGV, &sa, NULL);
    sigaction(SIGBUS,  &sa, NULL);
    sigaction(SIGILL,  &sa, NULL);
    sigaction(SIGFPE,  &sa, NULL);
}

/* ------------------------------------------------------------------ */
/* I/O helpers                                                        */
/* ------------------------------------------------------------------ */

static int read_exact(int fd, void *buf, size_t len) {
    uint8_t *p = (uint8_t *)buf;
    while (len > 0) {
        ssize_t n = read(fd, p, len);
        if (n <= 0) return -1;
        p += n;
        len -= (size_t)n;
    }
    return 0;
}

static int write_all(int fd, const void *buf, size_t len) {
    const uint8_t *p = (const uint8_t *)buf;
    while (len > 0) {
        ssize_t n = write(fd, p, len);
        if (n <= 0) return -1;
        p += n;
        len -= (size_t)n;
    }
    return 0;
}

static int wait_for_case_child(pid_t pid) {
    int status = 0;
    for (;;) {
        if (waitpid(pid, &status, 0) >= 0) {
            break;
        }
        if (errno == EINTR) {
            continue;
        }
        perror("waitpid case child");
        return -1;
    }
    if (WIFEXITED(status) && WEXITSTATUS(status) == 0) {
        return 0;
    }
    if (WIFSIGNALED(status)) {
        fprintf(stderr, "crosscheck harness case child died from signal %d\n", WTERMSIG(status));
    } else if (WIFEXITED(status)) {
        fprintf(stderr, "crosscheck harness case child exited with status %d\n", WEXITSTATUS(status));
    } else {
        fprintf(stderr, "crosscheck harness case child ended unexpectedly: status=0x%x\n", status);
    }
    return -1;
}

static uint64_t read_u64(const uint8_t **p) {
    uint64_t v;
    memcpy(&v, *p, 8);
    *p += 8;
    return v;
}

static uint32_t read_u32(const uint8_t **p) {
    uint32_t v;
    memcpy(&v, *p, 4);
    *p += 4;
    return v;
}

static uint16_t read_u16(const uint8_t **p) {
    uint16_t v;
    memcpy(&v, *p, 2);
    *p += 2;
    return v;
}

static void write_u16(uint8_t **p, uint16_t v) {
    memcpy(*p, &v, sizeof(v));
    *p += sizeof(v);
}

static void write_u32(uint8_t **p, uint32_t v) {
    memcpy(*p, &v, sizeof(v));
    *p += sizeof(v);
}

static void write_u64(uint8_t **p, uint64_t v) {
    memcpy(*p, &v, 8);
    *p += 8;
}

static uint64_t x87_ld80_slot_to_f64_bits(const uint8_t slot[16]) {
    struct extFloat80Mem ext;
    double value = 0.0;
    uint64_t bits = 0;
    memcpy(&ext, slot, sizeof(ext));
    __asm__ volatile(
        "fldt %1\n\t"
        "fstpl %0\n\t"
        : "=m"(value)
        : "m"(ext)
        : "st"
    );
    memcpy(&bits, &value, sizeof(bits));
    return bits;
}

static void x87_f64_bits_to_ld80_slot(uint64_t bits, uint8_t slot[16]) {
    struct extFloat80Mem ext;
    double value = 0.0;
    memcpy(&value, &bits, sizeof(value));
    memset(slot, 0, 16);
    __asm__ volatile(
        "fldl %1\n\t"
        "fstpt %0\n\t"
        : "=m"(ext)
        : "m"(value)
        : "st"
    );
    memcpy(slot, &ext, sizeof(ext));
}

static void x87_protocol_to_physical(
    const uint64_t x87_stack[X87_STACK_SLOTS],
    uint8_t x87_top,
    uint8_t x87_tag_abridged,
    uint8_t fp_register_format,
    uint16_t *fp_status,
    uint8_t *x87_ftw,
    uint8_t x87_st_mm[8][16]
) {
    *fp_status = (uint16_t)((*fp_status & 0xC7FFu) | (((uint16_t)x87_top & 7u) << 11));
    *x87_ftw = x87_tag_abridged;
    memset(x87_st_mm, 0, 8 * 16);
    for (size_t logical = 0; logical < X87_STACK_SLOTS; ++logical) {
        size_t physical = (uint8_t)(x87_top + logical) & 7u;
        if ((x87_tag_abridged & (1u << physical)) == 0) {
            continue;
        }
        if (fp_register_format == FP_REGISTER_FORMAT_MMX) {
            memcpy(x87_st_mm[logical], &x87_stack[physical], sizeof(uint64_t));
        } else {
            x87_f64_bits_to_ld80_slot(x87_stack[physical], x87_st_mm[logical]);
        }
    }
}

static void x87_physical_to_protocol(
    uint16_t fp_status,
    uint8_t x87_ftw,
    const uint8_t x87_st_mm[8][16],
    uint8_t fp_register_format,
    uint64_t x87_stack[X87_STACK_SLOTS],
    uint8_t *x87_top,
    uint8_t *x87_tag_abridged
) {
    *x87_top = (uint8_t)((fp_status >> 11) & 7u);
    *x87_tag_abridged = x87_ftw;
    for (size_t slot = 0; slot < X87_STACK_SLOTS; ++slot) {
        x87_stack[slot] = 0;
    }
    for (size_t logical = 0; logical < X87_STACK_SLOTS; ++logical) {
        size_t physical = (uint8_t)(*x87_top + logical) & 7u;
        if ((x87_ftw & (1u << physical)) == 0) {
            continue;
        }
        if (fp_register_format == FP_REGISTER_FORMAT_MMX) {
            memcpy(&x87_stack[physical], x87_st_mm[logical], sizeof(uint64_t));
        } else {
            x87_stack[physical] = x87_ld80_slot_to_f64_bits(x87_st_mm[logical]);
        }
    }
}

static void prepare_fp_state(
    XSaveArea *state,
    uint16_t fp_control,
    uint16_t fp_status,
    uint8_t x87_ftw,
    const uint8_t x87_st_mm[8][16],
    uint32_t mxcsr,
    const uint8_t xmm[VECTOR_REG_COUNT][VECTOR_REG_SIZE],
    const uint8_t ymm_hi[VECTOR_REG_COUNT][VECTOR_REG_SIZE]
) {
    memset(state, 0, sizeof(*state));
    state->legacy.fcw = fp_control;
    state->legacy.fsw = fp_status;
    state->legacy.ftw = x87_ftw;
    memcpy(state->legacy.st_mm, x87_st_mm, sizeof(state->legacy.st_mm));
    state->legacy.mxcsr = mxcsr;
    memcpy(state->legacy.xmm, xmm, sizeof(state->legacy.xmm));
    if (harness_has_avx) {
        state->xstate_bv = XSTATE_MASK_AVX;
        memcpy(state->ymm_hi, ymm_hi, sizeof(state->ymm_hi));
    } else {
        state->xstate_bv = XSTATE_MASK_FX;
    }
}

static void snapshot_fp_state(
    const XSaveArea *state,
    uint16_t *fp_control,
    uint16_t *fp_status,
    uint8_t *x87_ftw,
    uint8_t x87_st_mm[8][16],
    uint32_t *mxcsr,
    uint8_t xmm[VECTOR_REG_COUNT][VECTOR_REG_SIZE],
    uint8_t ymm_hi[VECTOR_REG_COUNT][VECTOR_REG_SIZE]
) {
    *fp_control = state->legacy.fcw;
    *fp_status = state->legacy.fsw;
    *x87_ftw = state->legacy.ftw;
    memcpy(x87_st_mm, state->legacy.st_mm, sizeof(state->legacy.st_mm));
    *mxcsr = state->legacy.mxcsr;
    memcpy(xmm, state->legacy.xmm, sizeof(state->legacy.xmm));
    if (harness_has_avx && (state->xstate_bv & XSTATE_YMM) != 0) {
        memcpy(ymm_hi, state->ymm_hi, sizeof(state->ymm_hi));
    } else {
        memset(ymm_hi, 0, VECTOR_REG_COUNT * VECTOR_REG_SIZE);
    }
}

/* ------------------------------------------------------------------ */
/* Execute one test case                                              */
/* ------------------------------------------------------------------ */

/* Globals accessed by the asm block — avoids register pressure. */
static uint64_t test_gpr[GPR_COUNT + 1]; /* [16] = code_page address */
static uint64_t test_rflags;
static uint64_t test_fs_base;
static uint64_t test_gs_base;
uint64_t saved_host_fs_base;
uint64_t saved_host_gs_base;

static void prepare_code_for_step(const uint8_t *code, uint16_t code_len,
                                  uint64_t guest_rip) {
    (void)guest_rip;
    memset(code_page, 0xCC, 4096);
    memcpy(code_page, code, code_len);
    code_page[code_len] = 0xCC;
}

static void execute_one_step(void) {
    memset(&saved_host_fp_state, 0, sizeof(saved_host_fp_state));
    memset(&resumed_fp_state, 0, sizeof(resumed_fp_state));
    resumed_mxcsr_from_signal = 0;
    resumed_mxcsr_from_signal_valid = 0;

    /* Set resume point for signal handler. */
    __asm__ volatile(
        "leaq 1f(%%rip), %%rax\n\t"
        "movq %%rax, %0\n\t"
        "leaq 3f(%%rip), %%rax\n\t"
        "movq %%rax, %1\n\t"
        : "=m"(resume_addr),
          "=m"(resume_skip_snapshot_addr)
        :
        : "rax"
    );

    __asm__ volatile(
        /* Save callee-saved registers. The signal handler jumps to label 1:
         * which is inside this asm block, bypassing the compiler's epilogue.
         * We must restore them ourselves. */
        "pushq %%rbx\n\t"
        "pushq %%rbp\n\t"
        "pushq %%r12\n\t"
        "pushq %%r13\n\t"
        "pushq %%r14\n\t"
        "pushq %%r15\n\t"
        /* Save RSP now (after pushes) so signal handler restores here. */
        "movq %%rsp, %[saved_rsp]\n\t"
        "cmpb $0, %[has_avx]\n\t"
        "je 10f\n\t"
        "movl %[xsave_lo], %%eax\n\t"
        "movl %[xsave_hi], %%edx\n\t"
        "xsave64 %[host_fp_mem]\n\t"
        "movl %[xsave_lo], %%eax\n\t"
        "movl %[xsave_hi], %%edx\n\t"
        "xrstor64 %[guest_fp_mem]\n\t"
        "jmp 11f\n\t"
        "10:\n\t"
        "fxsave %[host_fp_mem]\n\t"
        "fxrstor %[guest_fp_mem]\n\t"
        "11:\n\t"
        "cmpb $0, " ASM_SYM("harness_has_fsgsbase") "(%%rip)\n\t"
        "je 0f\n\t"
        "rdfsbase %%r10\n\t"
        "movq %%r10, " ASM_SYM("saved_host_fs_base") "(%%rip)\n\t"
        "rdgsbase %%r11\n\t"
        "movq %%r11, " ASM_SYM("saved_host_gs_base") "(%%rip)\n\t"
        "movq " ASM_SYM("test_fs_base") "(%%rip), %%r10\n\t"
        "movq " ASM_SYM("test_gs_base") "(%%rip), %%r11\n\t"
        "wrfsbase %%r10\n\t"
        "wrgsbase %%r11\n\t"
        "0:\n\t"
        /* Use RAX as base to load GPRs from test_gpr[]. */
        "leaq %[gpr_arr], %%rax\n\t"
        /* Load R15..R8 first. */
        "movq 120(%%rax), %%r15\n\t"
        "movq 112(%%rax), %%r14\n\t"
        "movq 104(%%rax), %%r13\n\t"
        "movq  96(%%rax), %%r12\n\t"
        "movq  88(%%rax), %%r11\n\t"
        "movq  80(%%rax), %%r10\n\t"
        "movq  72(%%rax), %%r9\n\t"
        "movq  64(%%rax), %%r8\n\t"
        /* Load RBP, RSI, RDI, RBX, RDX, RCX. */
        "movq  40(%%rax), %%rbp\n\t"
        "movq  48(%%rax), %%rsi\n\t"
        "movq  56(%%rax), %%rdi\n\t"
        "movq  24(%%rax), %%rbx\n\t"
        "movq  16(%%rax), %%rdx\n\t"
        "movq   8(%%rax), %%rcx\n\t"
        /* Program guest RFLAGS on the harness stack after all harness-side flag clobbers. */
        "pushq %[rflags]\n\t"
        "popfq\n\t"
        /* Load guest RSP and RAX last, then jump directly to guest RIP. */
        "movq  32(%%rax), %%rsp\n\t"
        "movq   0(%%rax), %%rax\n\t"
        "jmp *%[target]\n\t"
        /* Signal handler redirects RIP here, with harness RSP restored. */
        "1:\n\t"
        /* Snapshot the resumed guest register file from live hardware regs. */
        "movq %%rax, %[out_rax]\n\t"
        "movq %%rcx, %[out_rcx]\n\t"
        "movq %%rdx, %[out_rdx]\n\t"
        "movq %%rbx, %[out_rbx]\n\t"
        "movq %%rbp, %[out_rbp]\n\t"
        "movq %%rsi, %[out_rsi]\n\t"
        "movq %%rdi, %[out_rdi]\n\t"
        "movq %%r8,  %[out_r8]\n\t"
        "movq %%r9,  %[out_r9]\n\t"
        "movq %%r10, %[out_r10]\n\t"
        "movq %%r11, %[out_r11]\n\t"
        "movq %%r12, %[out_r12]\n\t"
        "movq %%r13, %[out_r13]\n\t"
        "movq %%r14, %[out_r14]\n\t"
        "movq %%r15, %[out_r15]\n\t"
        "3:\n\t"
        "cmpb $0, %[has_avx]\n\t"
        "je 12f\n\t"
        "movl %[xsave_lo], %%eax\n\t"
        "movl %[xsave_hi], %%edx\n\t"
        "xsave64 %[resumed_fp_mem]\n\t"
        "movl %[xsave_lo], %%eax\n\t"
        "movl %[xsave_hi], %%edx\n\t"
        "xrstor64 %[host_fp_mem]\n\t"
        "jmp 13f\n\t"
        "12:\n\t"
        "fxsave %[resumed_fp_mem]\n\t"
        "fxrstor %[host_fp_mem]\n\t"
        "13:\n\t"
        "cmpb $0, " ASM_SYM("harness_has_fsgsbase") "(%%rip)\n\t"
        "je 2f\n\t"
        "rdfsbase %%r10\n\t"
        "movq %%r10, " ASM_SYM("resumed_fs_base") "(%%rip)\n\t"
        "rdgsbase %%r11\n\t"
        "movq %%r11, " ASM_SYM("resumed_gs_base") "(%%rip)\n\t"
        "movq " ASM_SYM("saved_host_fs_base") "(%%rip), %%r10\n\t"
        "movq " ASM_SYM("saved_host_gs_base") "(%%rip), %%r11\n\t"
        "wrfsbase %%r10\n\t"
        "wrgsbase %%r11\n\t"
        "2:\n\t"
        /* Clear DF — test instruction may have set it (STD), and the
         * x86-64 ABI requires DF=0 on function entry/exit. */
        "cld\n\t"
        /* Restore callee-saved registers. */
        "popq %%r15\n\t"
        "popq %%r14\n\t"
        "popq %%r13\n\t"
        "popq %%r12\n\t"
        "popq %%rbp\n\t"
        "popq %%rbx\n\t"
        : [saved_rsp] "=m"(saved_harness_rsp),
          [out_rax] "=m"(resumed_gpr[0]),
          [out_rcx] "=m"(resumed_gpr[1]),
          [out_rdx] "=m"(resumed_gpr[2]),
          [out_rbx] "=m"(resumed_gpr[3]),
          [out_rbp] "=m"(resumed_gpr[5]),
          [out_rsi] "=m"(resumed_gpr[6]),
          [out_rdi] "=m"(resumed_gpr[7]),
          [out_r8] "=m"(resumed_gpr[8]),
          [out_r9] "=m"(resumed_gpr[9]),
          [out_r10] "=m"(resumed_gpr[10]),
          [out_r11] "=m"(resumed_gpr[11]),
          [out_r12] "=m"(resumed_gpr[12]),
          [out_r13] "=m"(resumed_gpr[13]),
          [out_r14] "=m"(resumed_gpr[14]),
          [out_r15] "=m"(resumed_gpr[15]),
          [host_fp_mem] "+m"(saved_host_fp_state),
          [resumed_fp_mem] "=m"(resumed_fp_state)
        : [gpr_arr] "m"(test_gpr),
          [target] "m"(test_gpr[GPR_COUNT]),
          [rflags] "m"(test_rflags),
          [guest_fp_mem] "m"(test_fp_state),
          [has_avx] "m"(harness_has_avx),
          [xsave_lo] "m"(xsave_mask_lo),
          [xsave_hi] "m"(xsave_mask_hi)
        : "memory", "cc",
          "rax", "rcx", "rdx", "rsi", "rdi",
          "r8", "r9", "r10", "r11",
          "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6", "xmm7",
          "xmm8", "xmm9", "xmm10", "xmm11", "xmm12", "xmm13", "xmm14", "xmm15"
    );
    snapshot_fp_state(
        &resumed_fp_state,
        &resumed_fp_control,
        &resumed_fp_status,
        &resumed_x87_ftw,
        resumed_x87_st_mm,
        &resumed_mxcsr,
        resumed_xmm,
        resumed_ymm_hi
    );
    if (resumed_mxcsr_from_signal_valid && step_stop_kind == STEP_STOP_FAULT) {
        resumed_mxcsr = resumed_mxcsr_from_signal;
    }
    x87_physical_to_protocol(
        resumed_fp_status,
        resumed_x87_ftw,
        resumed_x87_st_mm,
        test_fp_register_format,
        resumed_x87_stack,
        &resumed_x87_top,
        &resumed_x87_tag_abridged
    );
}

static void execute_test(const uint64_t gpr[16], uint64_t rflags,
                         uint16_t fp_status, uint16_t fp_control, uint32_t mxcsr,
                         uint64_t fs_base, uint64_t gs_base,
                         const uint64_t x87_stack[X87_STACK_SLOTS],
                         uint8_t x87_top,
                         uint8_t x87_tag_abridged,
                         uint8_t fp_register_format,
                         const uint8_t xmm[VECTOR_REG_COUNT][VECTOR_REG_SIZE],
                         const uint8_t ymm_hi[VECTOR_REG_COUNT][VECTOR_REG_SIZE],
                         const uint8_t *code, uint16_t code_len,
                         const uint8_t stack_init[STACK_WINDOW_SIZE]) {
    uint64_t current_gpr[GPR_COUNT];
    uint64_t current_rflags = rflags;
    uint16_t current_fp_status = fp_status;
    uint16_t current_fp_control = fp_control;
    uint8_t current_x87_ftw = 0;
    uint8_t current_x87_st_mm[8][16];
    uint64_t current_x87_stack[X87_STACK_SLOTS];
    uint8_t current_x87_top = x87_top;
    uint8_t current_x87_tag_abridged = x87_tag_abridged;
    uint32_t current_mxcsr = mxcsr;
    uint8_t current_xmm[VECTOR_REG_COUNT][VECTOR_REG_SIZE];
    uint8_t current_ymm_hi[VECTOR_REG_COUNT][VECTOR_REG_SIZE];
    uint64_t current_rip = GUEST_CODE_RIP;
    uint64_t current_fs_base = fs_base;
    uint64_t current_gs_base = gs_base;

    test_fp_register_format = fp_register_format;

    memset(stack_region, 0, STACK_MAP_SIZE);
    memcpy(stack_region + STACK_SIZE - STACK_WINDOW_SIZE, stack_init, STACK_WINDOW_SIZE);

    memcpy(current_gpr, gpr, GPR_COUNT * sizeof(uint64_t));
    memcpy(current_xmm, xmm, sizeof(current_xmm));
    memcpy(current_ymm_hi, ymm_hi, sizeof(current_ymm_hi));
    memcpy(current_x87_stack, x87_stack, sizeof(current_x87_stack));
    x87_protocol_to_physical(
        current_x87_stack,
        current_x87_top,
        current_x87_tag_abridged,
        fp_register_format,
        &current_fp_status,
        &current_x87_ftw,
        current_x87_st_mm
    );
    memcpy(retired_gpr, gpr, GPR_COUNT * sizeof(uint64_t));
    retired_rflags = rflags;
    retired_fp_status = current_fp_status;
    retired_fp_control = fp_control;
    retired_x87_ftw = current_x87_ftw;
    memcpy(retired_x87_st_mm, current_x87_st_mm, sizeof(retired_x87_st_mm));
    memcpy(retired_x87_stack, current_x87_stack, sizeof(retired_x87_stack));
    retired_x87_top = current_x87_top;
    retired_x87_tag_abridged = current_x87_tag_abridged;
    retired_mxcsr = mxcsr;
    retired_fs_base = fs_base;
    retired_gs_base = gs_base;
    memcpy(retired_xmm, xmm, sizeof(retired_xmm));
    memcpy(retired_ymm_hi, ymm_hi, sizeof(retired_ymm_hi));
    retired_rip = GUEST_CODE_RIP;
    test_code_len = code_len;

    /* SYSENTER from 64-bit user mode destabilizes the signal-frame RIP/RSP
     * handoff in this harness and can wedge the whole crosscheck session. The
     * instruction faults architecturally before retiring guest state, so
     * report it directly from the pre-step snapshot instead of executing it. */
    if (code_len == 2 && code[0] == 0x0f && code[1] == 0x34) {
        finish_fault_result(11, 1, current_rip, 0);
        return;
    }

    if (current_rip == GUEST_CODE_RIP + code_len) {
        finish_completed_result();
        return;
    }
    if (current_rip < GUEST_CODE_RIP || current_rip > GUEST_CODE_RIP + code_len) {
        finish_fault_result(11, 0, current_rip, current_rip);
        return;
    }

    prepare_code_for_step(code, code_len, current_rip);
    memcpy(test_gpr, current_gpr, GPR_COUNT * sizeof(uint64_t));
    prepare_fp_state(
        &test_fp_state,
        current_fp_control,
        current_fp_status,
        current_x87_ftw,
        current_x87_st_mm,
        current_mxcsr,
        current_xmm,
        current_ymm_hi
    );
    test_gpr[GPR_COUNT] = current_rip;
    test_rflags = current_rflags;
    test_fs_base = current_fs_base;
    test_gs_base = current_gs_base;
    resumed_fs_base = current_fs_base;
    resumed_gs_base = current_gs_base;
    current_step_guest_rip = current_rip;
    step_stop_kind = STEP_STOP_NONE;

    execute_one_step();

    if (step_stop_kind == STEP_STOP_COMPLETE) {
        commit_resumed_guest_state();
        finish_completed_result();
        return;
    }

    if (step_stop_kind == STEP_STOP_FETCH_FAULT || step_stop_kind == STEP_STOP_FAULT) {
        commit_resumed_guest_state();
        finish_fault_result(step_fault_signal, step_fault_si_code, step_fault_rip, step_fault_addr);
        return;
    }

    finish_fault_result(step_fault_signal, step_fault_si_code, step_fault_rip, step_fault_addr);
    return;
}

/* ------------------------------------------------------------------ */
/* Main loop                                                          */
/* ------------------------------------------------------------------ */

int main(int argc, char **argv) {
    if (argc == 2 && strcmp(argv[1], "--features") == 0) {
        printf("0x%016llx\n", (unsigned long long)detect_feature_mask());
        return 0;
    }
    if (argc == 2 && strcmp(argv[1], "--runtime") == 0) {
        puts(detect_runtime_kind());
        return 0;
    }
    if (argc == 2 && strcmp(argv[1], "--protocol") == 0) {
        printf("%u %u %u %u %u %u %u\n",
               (unsigned)REQ_HEADER_SIZE,
               (unsigned)RESP_HEADER_SIZE,
               (unsigned)STACK_WINDOW_SIZE,
               (unsigned)MAX_MEM_BYTES,
               (unsigned)GPR_COUNT,
               (unsigned)MAX_CODE_LEN,
               (unsigned)PROTOCOL_CAP_FORKSERVER);
        return 0;
    }
    if (argc == 3 && strcmp(argv[1], "--roundtrip-rflags") == 0) {
        char *end = NULL;
        uint64_t requested = strtoull(argv[2], &end, 0);
        if (end == argv[2] || *end != '\0') {
            return 2;
        }
        printf("0x%016llx\n", (unsigned long long)roundtrip_requested_rflags(requested));
        return 0;
    }
    if (argc == 3 && strcmp(argv[1], "--roundtrip-mxcsr") == 0) {
        char *end = NULL;
        unsigned long requested = strtoul(argv[2], &end, 0);
        if (end == argv[2] || *end != '\0') {
            return 2;
        }
        printf("0x%08x\n", roundtrip_requested_mxcsr((uint32_t)requested));
        return 0;
    }

    /* Map the code page at guest RIP so pushed return addresses and RIP-relative
     * control-flow match cross86 exactly. */
#ifdef __APPLE__
    code_page = mmap((void *)GUEST_CODE_RIP, 4096, PROT_READ | PROT_WRITE | PROT_EXEC,
                     MAP_PRIVATE | MAP_ANON | MAP_FIXED, -1, 0);
#else
    code_page = mmap((void *)GUEST_CODE_RIP, 4096, PROT_READ | PROT_WRITE | PROT_EXEC,
                     MAP_PRIVATE | MAP_ANON | MAP_FIXED, -1, 0);
#endif
    if (code_page == MAP_FAILED) {
        perror("mmap code_page");
        return 1;
    }

    /* Allocate stack at fixed address. */
    stack_region = mmap((void *)STACK_BASE_ADDR, STACK_MAP_SIZE,
                        PROT_READ | PROT_WRITE,
                        MAP_PRIVATE | MAP_ANON | MAP_FIXED, -1, 0);
    if (stack_region == MAP_FAILED) {
        perror("mmap stack_region");
        return 1;
    }

    {
        uint64_t feature_mask = detect_feature_mask();
        harness_has_fsgsbase = (feature_mask & FEATURE_FSGSBASE) != 0;
        harness_has_avx = (feature_mask & FEATURE_AVX) != 0;
        if (harness_has_avx) {
            xsave_mask_lo = (uint32_t)XSTATE_MASK_AVX;
            xsave_mask_hi = (uint32_t)(XSTATE_MASK_AVX >> 32);
        } else {
            xsave_mask_lo = 0;
            xsave_mask_hi = 0;
        }
    }
    install_signal_handlers();

    /* Use alternate signal stack so we can handle faults even with
     * a bogus test RSP. */
    {
        stack_t ss;
        ss.ss_sp = mmap(NULL, SIGSTKSZ, PROT_READ | PROT_WRITE,
                         MAP_PRIVATE | MAP_ANON, -1, 0);
        if (ss.ss_sp == MAP_FAILED) {
            perror("mmap sigaltstack");
            return 1;
        }
        ss.ss_size = SIGSTKSZ;
        ss.ss_flags = 0;
        if (sigaltstack(&ss, NULL) != 0) {
            perror("sigaltstack");
            return 1;
        }
        /* Update signal handlers to use alt stack. */
        struct sigaction sa;
        memset(&sa, 0, sizeof(sa));
        sa.sa_sigaction = signal_handler;
        sa.sa_flags = SA_SIGINFO | SA_ONSTACK;
        sigfillset(&sa.sa_mask);
        sigaction(SIGTRAP, &sa, NULL);
        sigaction(SIGSEGV, &sa, NULL);
        sigaction(SIGBUS,  &sa, NULL);
        sigaction(SIGILL,  &sa, NULL);
        sigaction(SIGFPE,  &sa, NULL);
    }

    static uint8_t req_header[REQ_HEADER_SIZE];
    static uint8_t req_mem[MAX_MEM_BYTES];
    static uint8_t req_stack[STACK_WINDOW_SIZE];
    static uint8_t resp_header[RESP_HEADER_SIZE];
    static uint8_t resp_mem[MAX_MEM_BYTES];
    static uint8_t resp_stack[STACK_WINDOW_SIZE];

    /* Main loop: read request, execute, write response. */
    for (;;) {
        if (read_exact(STDIN_FILENO, req_header, REQ_HEADER_SIZE) != 0)
            break; /* EOF or error — clean exit. */

        /* Parse request header. */
        const uint8_t *rp = req_header;
        uint8_t guest_mode = *rp++;
        uint64_t gpr[GPR_COUNT];
        for (int i = 0; i < GPR_COUNT; i++)
            gpr[i] = read_u64(&rp);
        uint64_t rflags = read_u64(&rp);
        uint16_t fp_status = read_u16(&rp);
        uint16_t fp_control = read_u16(&rp);
        uint32_t mxcsr = read_u32(&rp);
        uint64_t fs_base = read_u64(&rp);
        uint64_t gs_base = read_u64(&rp);
        uint64_t x87_stack[X87_STACK_SLOTS];
        for (int i = 0; i < X87_STACK_SLOTS; ++i) {
            x87_stack[i] = read_u64(&rp);
        }
        uint8_t x87_top = *rp++;
        uint8_t x87_tag_abridged = *rp++;
        uint8_t fp_register_format = *rp++;
        uint8_t xmm[VECTOR_REG_COUNT][VECTOR_REG_SIZE];
        memcpy(xmm, rp, sizeof(xmm));
        rp += sizeof(xmm);
        uint8_t ymm_hi[VECTOR_REG_COUNT][VECTOR_REG_SIZE];
        memcpy(ymm_hi, rp, sizeof(ymm_hi));
        rp += sizeof(ymm_hi);
        uint8_t code_bytes[MAX_CODE_LEN];
        memcpy(code_bytes, rp, MAX_CODE_LEN);
        rp += MAX_CODE_LEN;
        uint16_t code_len = read_u16(&rp);
        memcpy(guest_sigtrap_ends, rp, MAX_CODE_LEN);
        rp += MAX_CODE_LEN;
        memcpy(instruction_starts, rp, MAX_CODE_LEN);
        rp += MAX_CODE_LEN;
        uint64_t mem_base = read_u64(&rp);
        uint32_t mem_len = read_u32(&rp);
        uint8_t mem_layout = *rp++;
        if (guest_mode != GUEST_MODE_X86_64) {
            fprintf(stderr, "crosscheck harness only supports x86_64 requests today (got mode=%u)\n", guest_mode);
            return 2;
        }
        if (mem_len > MAX_MEM_BYTES) {
            break;
        }
        if (mem_len > 0 && read_exact(STDIN_FILENO, req_mem, mem_len) != 0) {
            break;
        }
        if (read_exact(STDIN_FILENO, req_stack, STACK_WINDOW_SIZE) != 0) {
            break;
        }

        pid_t child = fork();
        if (child < 0) {
            perror("fork case child");
            return 1;
        }
        if (child > 0) {
            if (wait_for_case_child(child) != 0) {
                return 1;
            }
            continue;
        }

        /* Set up memory region if requested. */
        mem_region = NULL;
        mem_region_base = 0;
        mem_region_len = 0;
        mem_region_observe_len = 0;
        if (mem_base != 0 && mem_len > 0) {
            size_t observed_len = observed_mem_len(mem_len);
            mem_region = mmap((void *)mem_base, observed_len,
                              PROT_READ | PROT_WRITE,
                              MAP_PRIVATE | MAP_ANON | MAP_FIXED, -1, 0);
            if (mem_region != MAP_FAILED) {
                memset(mem_region, MEM_CANARY_FILL, observed_len);
                memcpy(mem_region, req_mem, mem_len);
                if (mem_layout == MEM_LAYOUT_READ_WRITE_THEN_READ_ONLY) {
                    size_t readonly_offset = mem_len / 2;
                    size_t readonly_len = observed_len - readonly_offset;
                    if (readonly_offset != 0 &&
                        (mem_len % 2) == 0 &&
                        mprotect(mem_region + readonly_offset, readonly_len, PROT_READ) == 0) {
                        mem_region_base = mem_base;
                        mem_region_len = mem_len;
                        mem_region_observe_len = (uint32_t)observed_len;
                    } else {
                        munmap(mem_region, observed_len);
                        mem_region = NULL;
                    }
                } else if (mem_layout == MEM_LAYOUT_NONE || mem_layout == MEM_LAYOUT_READ_WRITE) {
                    mem_region_base = mem_base;
                    mem_region_len = mem_len;
                    mem_region_observe_len = (uint32_t)observed_len;
                } else {
                    munmap(mem_region, observed_len);
                    mem_region = NULL;
                }
            } else {
                mem_region = NULL;
            }
        }

        /* Execute. */
        memset(&result, 0, sizeof(result));
        execute_test(
            gpr,
            rflags,
            fp_status,
            fp_control,
            mxcsr,
            fs_base,
            gs_base,
            x87_stack,
            x87_top,
            x87_tag_abridged,
            fp_register_format,
            xmm,
            ymm_hi,
            code_bytes,
            code_len,
            req_stack
        );

        /* Build response header. */
        uint8_t *wp = resp_header;
        for (int i = 0; i < GPR_COUNT; i++)
            write_u64(&wp, result.gpr[i]);
        write_u64(&wp, result.rflags);
        write_u16(&wp, result.fp_status);
        write_u16(&wp, result.fp_control);
        write_u32(&wp, result.mxcsr);
        write_u64(&wp, result.fs_base);
        write_u64(&wp, result.gs_base);
        for (int i = 0; i < X87_STACK_SLOTS; ++i) {
            write_u64(&wp, result.x87_stack[i]);
        }
        *wp++ = result.x87_top;
        *wp++ = result.x87_tag_abridged;
        memcpy(wp, result.xmm, sizeof(result.xmm));
        wp += sizeof(result.xmm);
        memcpy(wp, result.ymm_hi, sizeof(result.ymm_hi));
        wp += sizeof(result.ymm_hi);
        *wp++ = result.faulted;
        *wp++ = result.fault_signal;
        *wp++ = result.fault_generated;
        *wp++ = result.fault_trap;
        *wp++ = result.fault_si_code;
        write_u16(&wp, result.fault_error_code);
        write_u64(&wp, result.final_rip);
        write_u64(&wp, result.fault_rip);
        write_u64(&wp, result.fault_addr);
        write_u32(&wp, mem_region_observe_len);

        memset(resp_mem, 0, MAX_MEM_BYTES);
        memcpy(resp_stack, stack_region + STACK_SIZE - STACK_WINDOW_SIZE, STACK_WINDOW_SIZE);
        if (mem_region != NULL) {
            memcpy(resp_mem, mem_region, mem_region_observe_len);
            munmap(mem_region, mem_region_observe_len);
        }

        if (write_all(STDOUT_FILENO, resp_header, RESP_HEADER_SIZE) != 0)
            _exit(1);
        if (mem_region_observe_len > 0 && write_all(STDOUT_FILENO, resp_mem, mem_region_observe_len) != 0)
            _exit(1);
        if (write_all(STDOUT_FILENO, resp_stack, STACK_WINDOW_SIZE) != 0)
            _exit(1);
        _exit(0);
    }

    return 0;
}
