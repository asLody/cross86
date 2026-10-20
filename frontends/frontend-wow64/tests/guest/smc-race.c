#include <windows.h>
#include <stdio.h>

static volatile LONG stop;
static volatile LONG ready;
static volatile LONG calls;
static volatile LONG failed;
static int (*operation)(void);
static unsigned char *code_page;

static DWORD WINAPI execute_code(void *argument)
{
    (void)argument;
    InterlockedIncrement(&ready);
    while (!InterlockedCompareExchange(&stop, 0, 0))
    {
        if (operation() != 7)
            InterlockedExchange(&failed, 1);
        InterlockedIncrement(&calls);
    }
    return 0;
}

static DWORD WINAPI write_code_page(void *argument)
{
    volatile LONG *data = (volatile LONG *)(code_page + 2048) + (ULONG_PTR)argument;
    LONG writes = 0;

    InterlockedIncrement(&ready);
    while (!InterlockedCompareExchange(&stop, 0, 0))
    {
        ++writes;
        if (writes & 1)
            InterlockedExchange(data, writes);
        else
            *data = writes;
        if (!(writes & 31))
            FlushInstructionCache(GetCurrentProcess(), code_page, 6);
    }
    return 0;
}

int main(void)
{
    unsigned char *page = VirtualAlloc(NULL, 4096, MEM_RESERVE | MEM_COMMIT,
                                       PAGE_EXECUTE_READWRITE);
    HANDLE workers[6];
    unsigned int i;

    if (!page)
        return 1;
    page[0] = 0xb8;
    page[1] = 7;
    page[2] = page[3] = page[4] = 0;
    page[5] = 0xc3;
    operation = (int (*)(void))page;
    code_page = page;
    FlushInstructionCache(GetCurrentProcess(), page, 6);
    for (i = 0; i < 3; ++i)
    {
        workers[i] = CreateThread(NULL, 0, execute_code, NULL, 0, NULL);
        if (!workers[i])
            return 2;
    }
    for (i = 3; i < 6; ++i)
    {
        workers[i] = CreateThread(NULL, 0, write_code_page, (void *)(ULONG_PTR)(i - 3), 0, NULL);
        if (!workers[i])
            return 2;
    }
    while (InterlockedCompareExchange(&ready, 0, 0) != 6)
        Sleep(0);

    /* Code protection and retirement race with writes to data on the same page. */
    Sleep(5000);
    InterlockedExchange(&stop, 1);
    DWORD wait = WaitForMultipleObjects(6, workers, TRUE, 5000);
    if (wait != WAIT_OBJECT_0)
    {
        printf("smc-race: join=%lu error=%lu calls=%ld stop=%ld failed=%ld\n",
               wait, GetLastError(), calls, stop, failed);
        for (i = 0; i < 6; ++i)
        {
            DWORD status = 0;
            BOOL queried = GetExitCodeThread(workers[i], &status);
            printf("smc-race: worker=%u queried=%d exit=%lu\n", i, queried, status);
        }
        fflush(stdout);
        DWORD late = WaitForMultipleObjects(6, workers, TRUE, 5000);
        printf("smc-race: diagnostic second join=%lu calls=%ld\n", late, calls);
        fflush(stdout);
        return 3;
    }
    for (i = 0; i < 6; ++i)
        CloseHandle(workers[i]);
    VirtualFree(page, 0, MEM_RELEASE);
    if (failed || !calls)
        return 4;
    return 77;
}
