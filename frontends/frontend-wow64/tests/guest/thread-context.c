#include <windows.h>

static volatile LONG ready;
static volatile LONG stop;

static DWORD WINAPI worker(void *argument)
{
    volatile ULONG value = (ULONG)(ULONG_PTR)argument;

    InterlockedExchange(&ready, 1);
    while (!InterlockedCompareExchange(&stop, 0, 0))
        value = value * 1664525u + 1013904223u;
    return value != 0;
}

int main(void)
{
    HANDLE thread = CreateThread(NULL, 0, worker, (void *)1, 0, NULL);
    CONTEXT context = {0};
    DWORD previous;

    if (!thread)
        return 1;
    while (!InterlockedCompareExchange(&ready, 0, 0))
        Sleep(0);

    previous = SuspendThread(thread);
    if (previous == (DWORD)-1)
        return 2;

    context.ContextFlags = CONTEXT_CONTROL | CONTEXT_INTEGER;
    if (!GetThreadContext(thread, &context))
        return 3;
    if (!context.Eip || !context.Esp)
        return 4;

    InterlockedExchange(&stop, 1);
    if (ResumeThread(thread) == (DWORD)-1)
        return 5;
    if (WaitForSingleObject(thread, 5000) != WAIT_OBJECT_0)
        return 6;

    CloseHandle(thread);
    return 71;
}
