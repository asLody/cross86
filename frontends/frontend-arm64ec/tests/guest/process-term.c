#include <windows.h>

static volatile LONG ready;

static DWORD WINAPI worker(void *unused) {
    (void)unused;
    InterlockedIncrement(&ready);
    for (;;) {
        YieldProcessor();
    }
}

int main(void) {
    HANDLE threads[4];
    for (int i = 0; i < 4; ++i) {
        threads[i] = CreateThread(NULL, 0, worker, NULL, 0, NULL);
        if (!threads[i]) {
            return 2;
        }
    }
    while (InterlockedCompareExchange(&ready, 0, 0) != 4) {
        Sleep(0);
    }
    ExitProcess(64);
}
