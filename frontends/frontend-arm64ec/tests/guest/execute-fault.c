#include <stdint.h>
#include <windows.h>

extern void call_null(void);

static int execute_fault_filter(EXCEPTION_POINTERS *exception) {
    EXCEPTION_RECORD *record = exception->ExceptionRecord;
    CONTEXT *context = exception->ContextRecord;
    if (record->ExceptionCode != EXCEPTION_ACCESS_VIOLATION ||
        record->NumberParameters < 2 || record->ExceptionInformation[0] != 8 ||
        record->ExceptionInformation[1] != 0 || context->Rip != 0) {
        return EXCEPTION_CONTINUE_SEARCH;
    }
    return EXCEPTION_EXECUTE_HANDLER;
}

int main(void) {
    __try {
        call_null();
        return 1;
    } __except (execute_fault_filter(GetExceptionInformation())) {
        return 79;
    }
}
