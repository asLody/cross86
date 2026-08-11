#include <windows.h>

static volatile LONG handled;

extern int divide_fault(void);

static LONG CALLBACK handler(EXCEPTION_POINTERS *pointers)
{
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

    registration = AddVectoredExceptionHandler(1, handler);
    if (!registration)
        return 2;
    result = divide_fault();
    RemoveVectoredExceptionHandler(registration);

    if (handled != 1)
        return 80 + handled;
    if (result != 73)
        return result & 0xff;
    return 72;
}
