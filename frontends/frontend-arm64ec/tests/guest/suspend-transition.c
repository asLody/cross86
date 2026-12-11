#include <windows.h>

static volatile LONG phase;
static volatile LONG word;
static volatile LONG stop;

static BOOL(WINAPI *wait_address)(volatile VOID *, PVOID, SIZE_T, DWORD);
static VOID(WINAPI *wake_all)(PVOID);

static DWORD WINAPI worker(void *unused) {
    LONG expected = 0;
    (void)unused;
    while (!stop) {
        InterlockedExchange(&phase, 1);
        wait_address((volatile void *)&word, &expected, sizeof(expected), 2);
        InterlockedExchange(&phase, 0);
    }
    return 0;
}

int main(void) {
    HMODULE kernelbase = GetModuleHandleA("kernelbase.dll");
    HANDLE thread;
    CONTEXT context;
    unsigned i;

    wait_address = (void *)GetProcAddress(kernelbase, "WaitOnAddress");
    wake_all = (void *)GetProcAddress(kernelbase, "WakeByAddressAll");
    if (!wait_address || !wake_all) return 2;

    thread = CreateThread(NULL, 0, worker, NULL, 0, NULL);
    if (!thread) return 3;

    for (i = 0; i < 20000; ++i) {
        while (!phase) SwitchToThread();
        if (SuspendThread(thread) == (DWORD)-1) return 4;

        ZeroMemory(&context, sizeof(context));
        context.ContextFlags = CONTEXT_FULL;
        if (!GetThreadContext(thread, &context) || !context.Rip || !context.Rsp) return 5;
        if (ResumeThread(thread) == (DWORD)-1) return 6;

        InterlockedExchange(&word, 1);
        wake_all((void *)&word);
        InterlockedExchange(&word, 0);
    }

    stop = 1;
    InterlockedExchange(&word, 1);
    wake_all((void *)&word);
    if (WaitForSingleObject(thread, 5000) != WAIT_OBJECT_0) return 7;
    CloseHandle(thread);
    return 93;
}
