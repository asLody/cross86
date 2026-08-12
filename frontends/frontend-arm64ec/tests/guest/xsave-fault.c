#include <stdint.h>
#include <windows.h>

extern void xsave_fault_run(void *area);
extern char xsave_fault_instruction;

static uint8_t *protected_page;
static volatile LONG faults;
static volatile LONG access;
static volatile ULONG_PTR address;
static volatile LONG expected_access;

static LONG CALLBACK handle_fault(EXCEPTION_POINTERS *pointers) {
    CONTEXT *context = pointers->ContextRecord;
    EXCEPTION_RECORD *record = pointers->ExceptionRecord;
    if (record->ExceptionCode != EXCEPTION_ACCESS_VIOLATION ||
        context->Rip != (DWORD64)(uintptr_t)&xsave_fault_instruction ||
        record->NumberParameters != 2) {
        return EXCEPTION_CONTINUE_SEARCH;
    }
    access = (LONG)record->ExceptionInformation[0];
    address = record->ExceptionInformation[1];
    InterlockedIncrement(&faults);
    DWORD old;
    VirtualProtect(protected_page, 4096, PAGE_READWRITE, &old);
    return EXCEPTION_CONTINUE_EXECUTION;
}

int main(void) {
    uint8_t *pages = VirtualAlloc(NULL, 12288, MEM_RESERVE | MEM_COMMIT,
                                  PAGE_READWRITE);
    if (!pages) {
        return 2;
    }
    PVOID handler = AddVectoredExceptionHandler(1, handle_fault);
    if (!handler) {
        return 4;
    }
    protected_page = pages + 4096;
    DWORD old;
    expected_access = 0;
    if (!VirtualProtect(protected_page, 4096, PAGE_NOACCESS, &old)) {
        return 3;
    }
    xsave_fault_run(protected_page - 256);
    ULONG_PTR expected = (ULONG_PTR)(protected_page - 256 + 831);
    int passed = faults == 1 && access == expected_access && address == expected;

    faults = 0;
    expected_access = 1;
    if (!VirtualProtect(protected_page, 4096, PAGE_READONLY, &old)) {
        return 3;
    }
    xsave_fault_run(protected_page - 256);
    passed &= faults == 1 && access == expected_access && address == expected;

    RemoveVectoredExceptionHandler(handler);
    VirtualFree(pages, 0, MEM_RELEASE);
    return passed ? 90 : 8;
}
