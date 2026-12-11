#include <stdint.h>
#include <windows.h>

extern uintptr_t ret_fault_rsp;
extern void ret_to_unmapped(void);

static LONG CALLBACK execute_fault_handler(EXCEPTION_POINTERS *exception) {
    const uintptr_t target = 0x4e1c;
    EXCEPTION_RECORD *record = exception->ExceptionRecord;
    CONTEXT *context = exception->ContextRecord;
    int valid = record->ExceptionCode == EXCEPTION_ACCESS_VIOLATION &&
                record->ExceptionAddress == (void *)target && record->NumberParameters >= 2 &&
                record->ExceptionInformation[0] == 8 &&
                record->ExceptionInformation[1] == target && context->Rip == target &&
                context->Rsp == ret_fault_rsp + 0x18;
    ExitProcess(valid ? 81 : 1);
}

int main(void) {
    if (!AddVectoredExceptionHandler(1, execute_fault_handler)) return 2;
    ret_to_unmapped();
    return 3;
}
