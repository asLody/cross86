#include <windows.h>

static volatile LONG ready;
static volatile LONG64 counter;

static DWORD WINAPI worker(void *unused) {
    (void)unused;
    ready = 1;
    for (;;) {
        counter++;
    }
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

    if (!TerminateThread(thread, 0x55)) {
        return 3;
    }
    if (WaitForSingleObject(thread, 5000) != WAIT_OBJECT_0) {
        return 4;
    }

    DWORD exit_code = 0;
    if (!GetExitCodeThread(thread, &exit_code) || exit_code != 0x55) {
        return 5;
    }
    CloseHandle(thread);
    return 50;
}
