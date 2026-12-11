#include <windows.h>

static volatile LONG handled;
static volatile LONG write_handled;
static volatile LONG *protected_page;

extern int divide_fault(void);

static LONG CALLBACK handler(EXCEPTION_POINTERS *pointers)
{
    if (pointers->ExceptionRecord->ExceptionCode == EXCEPTION_ACCESS_VIOLATION &&
        pointers->ExceptionRecord->NumberParameters >= 2 &&
        pointers->ExceptionRecord->ExceptionInformation[0] == 1 &&
        pointers->ExceptionRecord->ExceptionInformation[1] == (ULONG_PTR)protected_page)
    {
        DWORD previous;

        if (!VirtualProtect((void *)protected_page, sizeof(*protected_page),
                            PAGE_READWRITE, &previous))
            return EXCEPTION_CONTINUE_SEARCH;
        InterlockedIncrement(&write_handled);
        return EXCEPTION_CONTINUE_EXECUTION;
    }
    if (pointers->ExceptionRecord->ExceptionCode != EXCEPTION_INT_DIVIDE_BY_ZERO)
        return EXCEPTION_CONTINUE_SEARCH;

    InterlockedIncrement(&handled);
    pointers->ContextRecord->Eax = 73;
    pointers->ContextRecord->Eip += 2;
    return EXCEPTION_CONTINUE_EXECUTION;
}

int main(void)
{
    PVOID registration;
    int result;
    DWORD previous;

    registration = AddVectoredExceptionHandler(1, handler);
    if (!registration)
        return 2;
    result = divide_fault();
    protected_page = VirtualAlloc(NULL, 4096, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
    if (!protected_page)
        return 3;
    if (!VirtualProtect((void *)protected_page, 4096, PAGE_READONLY, &previous))
        return 4;
    *protected_page = 123;
    if (write_handled != 1 || *protected_page != 123)
        return 5;
    VirtualFree((void *)protected_page, 0, MEM_RELEASE);
    RemoveVectoredExceptionHandler(registration);

    if (handled != 1)
        return 80 + handled;
    if (result != 73)
        return result & 0xff;
    return 72;
}
