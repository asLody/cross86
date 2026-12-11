#include <stdint.h>
#include <windows.h>

extern int call_on_guarded_stack(void *stack_top);

static uintptr_t expected_rsp;
static volatile LONG faults;

static LONG CALLBACK handler(EXCEPTION_POINTERS *exception) {
    if (exception->ExceptionRecord->ExceptionCode != EXCEPTION_GUARD_PAGE) {
        return EXCEPTION_CONTINUE_SEARCH;
    }
    if (exception->ContextRecord->Rsp != expected_rsp) {
        ExitProcess(1);
    }
    InterlockedIncrement(&faults);
    return EXCEPTION_CONTINUE_EXECUTION;
}

int main(void) {
    SYSTEM_INFO info;
    GetSystemInfo(&info);
    SIZE_T page = info.dwPageSize;
    unsigned char *pages = VirtualAlloc(NULL, page * 4, MEM_RESERVE | MEM_COMMIT,
                                        PAGE_READWRITE);
    if (pages == NULL) {
        return 2;
    }
    DWORD old_protect;
    if (!VirtualProtect(pages + page * 2, page, PAGE_READWRITE | PAGE_GUARD,
                        &old_protect)) {
        return 3;
    }
    PVOID veh = AddVectoredExceptionHandler(1, handler);
    if (veh == NULL) {
        return 4;
    }
    expected_rsp = (uintptr_t)(pages + page * 3);
    int unbalanced = call_on_guarded_stack((void *)expected_rsp);
    RemoveVectoredExceptionHandler(veh);
    VirtualFree(pages, 0, MEM_RELEASE);
    if (unbalanced != 0 || faults != 1) {
        return 5;
    }
    return 72;
}
