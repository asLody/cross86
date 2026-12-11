#include <windows.h>

static HANDLE ready;
static volatile LONG callbacks;
static volatile LONG failure;

static VOID CALLBACK second_apc(ULONG_PTR data) {
    if (data != 2 || InterlockedIncrement(&callbacks) != 2) {
        failure = 1;
    }
}

static VOID CALLBACK first_apc(ULONG_PTR data) {
    if (data != 1 || InterlockedIncrement(&callbacks) != 1) {
        failure = 1;
    }
    HANDLE thread = OpenThread(THREAD_SET_CONTEXT, FALSE, GetCurrentThreadId());
    if (!thread || !QueueUserAPC(second_apc, thread, 2)) {
        failure = 1;
    }
    if (thread) {
        CloseHandle(thread);
    }
    if (SleepEx(5000, TRUE) != WAIT_IO_COMPLETION) {
        failure = 1;
    }
}

static DWORD WINAPI worker(void *unused) {
    (void)unused;
    SetEvent(ready);
    return SleepEx(5000, TRUE) == WAIT_IO_COMPLETION ? 0 : 1;
}

int main(void) {
    ready = CreateEventW(NULL, TRUE, FALSE, NULL);
    HANDLE thread = CreateThread(NULL, 0, worker, NULL, 0, NULL);
    if (!ready || !thread || WaitForSingleObject(ready, 5000) != WAIT_OBJECT_0) {
        return 2;
    }
    if (!QueueUserAPC(first_apc, thread, 1) ||
        WaitForSingleObject(thread, 10000) != WAIT_OBJECT_0) {
        return 3;
    }
    DWORD worker_status = 1;
    GetExitCodeThread(thread, &worker_status);
    CloseHandle(thread);
    CloseHandle(ready);
    return !failure && callbacks == 2 && worker_status == 0 ? 66 : 4;
}
