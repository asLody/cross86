#include <windows.h>

static volatile LONG ready;
static volatile LONG resume_worker;
static volatile ULONG64 observed_flags;

static DWORD WINAPI worker(void *unused) {
    (void)unused;
    ready = 1;

    ULONG64 flags;
    __asm__ volatile(
        "movb $0x0f, %%al\n\t"
        "addb $1, %%al\n\t"
        "std\n\t"
        "1:\n\t"
        "movl %[resume], %%ecx\n\t"
        "jrcxz 1b\n\t"
        "pushfq\n\t"
        "popq %0\n\t"
        "cld"
        : "=r"(flags)
        : [resume] "m"(resume_worker)
        : "rax", "rcx", "cc", "memory");
    observed_flags = flags;
    return 0;
}

int main(void) {
    HANDLE thread = CreateThread(NULL, 0, worker, NULL, 0, NULL);
    if (!thread) {
        return 2;
    }
    while (!ready) {
        Sleep(0);
    }
    Sleep(10);

    if (SuspendThread(thread) == (DWORD)-1) {
        return 3;
    }
    CONTEXT context = {0};
    context.ContextFlags = CONTEXT_FULL;
    if (!GetThreadContext(thread, &context)) {
        return 4;
    }
    if (ResumeThread(thread) == (DWORD)-1) {
        return 5;
    }

    resume_worker = 1;
    if (WaitForSingleObject(thread, 5000) != WAIT_OBJECT_0) {
        return 6;
    }
    CloseHandle(thread);

    const ULONG64 tested = (1ull << 2) | (1ull << 4) | (1ull << 10);
    const ULONG64 expected = (1ull << 4) | (1ull << 10);
    return (observed_flags & tested) == expected ? 51 : 7;
}
