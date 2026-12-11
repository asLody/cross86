#include <stdint.h>
#include <string.h>
#include <windows.h>

static volatile LONG guard_hits;
static volatile LONG *guard_page;
static volatile DWORD overflow_tid;
static volatile DWORD overflow_safe_esp;
static volatile LONG overflow_seen;

static volatile LONG fp_ready;
static volatile LONG fp_go;
static uint32_t fp_xmm_out[4];
static double fp_st0_out;

static void __attribute__((noreturn, noinline)) overflow_exit_trampoline(void)
{
    ExitThread(77);
}

static LONG CALLBACK veh_handler(EXCEPTION_POINTERS *pointers)
{
    EXCEPTION_RECORD *record = pointers->ExceptionRecord;
    CONTEXT *ctx = pointers->ContextRecord;

    if (record->ExceptionCode == STATUS_GUARD_PAGE_VIOLATION &&
        record->NumberParameters >= 2 &&
        record->ExceptionInformation[0] == 1 &&
        record->ExceptionInformation[1] == (ULONG_PTR)guard_page)
    {
        InterlockedIncrement(&guard_hits);
        return EXCEPTION_CONTINUE_EXECUTION;
    }

    if (GetCurrentThreadId() == overflow_tid &&
        record->ExceptionCode == EXCEPTION_STACK_OVERFLOW)
    {
        InterlockedExchange(&overflow_seen, 1);
        ctx->Eip = (DWORD)(uintptr_t)overflow_exit_trampoline;
        ctx->Esp = overflow_safe_esp & ~15u;
        return EXCEPTION_CONTINUE_EXECUTION;
    }

    return EXCEPTION_CONTINUE_SEARCH;
}

static uint32_t __attribute__((noinline)) burn_stack(uint32_t depth)
{
    volatile unsigned char buf[4096];
    buf[0] = (unsigned char)depth;
    buf[4095] = (unsigned char)(depth ^ 0x5a);
    if (depth == 0xffffffffu)
        return buf[0];
    return burn_stack(depth + 1) + buf[4095];
}

static DWORD WINAPI overflow_worker(void *arg)
{
    volatile uint32_t anchor = 0;
    (void)arg;
    overflow_tid = GetCurrentThreadId();
    overflow_safe_esp = (DWORD)(uintptr_t)&anchor;
    return burn_stack(1);
}

static DWORD WINAPI fp_worker(void *arg)
{
    static const uint32_t pattern[4] = {
        0x11223344u, 0x55667788u, 0x99aabbcdu, 0xddeeff00u
    };
    double initial = 3.5;
    (void)arg;

    __asm__ __volatile__(
        "movdqu (%0), %%xmm0\n\t"
        "fldl (%1)\n\t"
        :
        : "r"(pattern), "r"(&initial)
        : "xmm0", "memory");

    InterlockedExchange(&fp_ready, 1);
    while (!InterlockedCompareExchange(&fp_go, 0, 0))
    {
        __asm__ __volatile__("pause" ::: "memory");
    }

    __asm__ __volatile__(
        "movdqu %%xmm0, (%0)\n\t"
        "fstpl (%1)\n\t"
        :
        : "r"(fp_xmm_out), "r"(&fp_st0_out)
        : "memory");

    return 0;
}

int main(void)
{
    PVOID registration = AddVectoredExceptionHandler(1, veh_handler);
    if (!registration)
        return 1;

    guard_page = VirtualAlloc(NULL, 4096, MEM_RESERVE | MEM_COMMIT,
                              PAGE_READWRITE | PAGE_GUARD);
    if (!guard_page)
        return 2;
    *guard_page = 0x12345678;
    if (guard_hits != 1 || *guard_page != 0x12345678)
        return 3;
    VirtualFree((void *)guard_page, 0, MEM_RELEASE);

    HANDLE thread = CreateThread(NULL, 65536, overflow_worker, NULL, 0, NULL);
    if (!thread)
        return 4;
    if (WaitForSingleObject(thread, 10000) != WAIT_OBJECT_0)
        return 5;
    DWORD exit_code = 0;
    if (!GetExitCodeThread(thread, &exit_code))
        return 6;
    CloseHandle(thread);
    if (!overflow_seen || exit_code != 77)
        return 7;

    HANDLE fp_thread = CreateThread(NULL, 0, fp_worker, NULL, 0, NULL);
    if (!fp_thread)
        return 8;
    while (!InterlockedCompareExchange(&fp_ready, 0, 0))
        Sleep(0);
    if (SuspendThread(fp_thread) == (DWORD)-1)
        return 9;

    CONTEXT ctx;
    memset(&ctx, 0xaa, sizeof(ctx));
    ctx.ContextFlags = CONTEXT_FLOATING_POINT;
    if (!GetThreadContext(fp_thread, &ctx))
        return 10;
    if ((ctx.FloatSave.ControlWord & 0xffffu) == 0)
        return 11;
    memset(ctx.ExtendedRegisters, 0xff, sizeof(ctx.ExtendedRegisters));
    ctx.ContextFlags = CONTEXT_FLOATING_POINT;
    if (!SetThreadContext(fp_thread, &ctx))
        return 12;

    InterlockedExchange(&fp_go, 1);
    if (ResumeThread(fp_thread) == (DWORD)-1)
        return 13;
    if (WaitForSingleObject(fp_thread, 5000) != WAIT_OBJECT_0)
        return 14;
    CloseHandle(fp_thread);

    if (fp_xmm_out[0] != 0x11223344u || fp_xmm_out[1] != 0x55667788u ||
        fp_xmm_out[2] != 0x99aabbcdu || fp_xmm_out[3] != 0xddeeff00u)
        return 15;
    if (fp_st0_out != 3.5)
        return 16;

    RemoveVectoredExceptionHandler(registration);
    return 81;
}
