#include <windows.h>

static volatile LONG ready;
static volatile LONG stop;
static volatile LONG64 counter;

static DWORD WINAPI worker(void *unused) {
    (void)unused;
    ready = 1;
    while (!stop) {
        counter++;
    }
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
    if (!GetThreadContext(thread, &context) || context.Rip == 0) {
        return 4;
    }
    LONG64 suspended = counter;
    Sleep(10);
    if (counter != suspended) {
        return 5;
    }
    if (ResumeThread(thread) == (DWORD)-1) {
        return 6;
    }
    Sleep(10);
    if (counter == suspended) {
        return 7;
    }

    stop = 1;
    if (WaitForSingleObject(thread, 5000) != WAIT_OBJECT_0) {
        return 8;
    }
    CloseHandle(thread);
    return 49;
}
