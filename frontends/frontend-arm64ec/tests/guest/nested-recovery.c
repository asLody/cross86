#include <stdint.h>
#include <string.h>
#include <windows.h>

typedef int (*generated_fn)(void);

extern int nested_outer(void);
extern char nested_outer_fault;
extern char nested_outer_resume;
extern int nested_inner(void);
extern char nested_inner_fault;
extern char nested_inner_resume;

static unsigned char *code;
static volatile LONG exceptions;
static volatile LONG failure;

static LONG CALLBACK handle_exception(EXCEPTION_POINTERS *pointers) {
    CONTEXT *context = pointers->ContextRecord;
    EXCEPTION_RECORD *record = pointers->ExceptionRecord;
    LONG index = InterlockedIncrement(&exceptions);

    if (record->ExceptionCode != EXCEPTION_ACCESS_VIOLATION) {
        failure = 1;
        return EXCEPTION_CONTINUE_SEARCH;
    }
    if (index == 1 && context->Rip == (DWORD64)&nested_outer_fault) {
        if (nested_inner() != 0x22 || exceptions != 2) {
            failure = 1;
        }
        code[1] = 0x33;
        FlushInstructionCache(GetCurrentProcess(), code, 6);
        if (((generated_fn)code)() != 0x33) {
            failure = 1;
        }
        context->Rip = (DWORD64)&nested_outer_resume;
        return EXCEPTION_CONTINUE_EXECUTION;
    }
    if (index == 2 && context->Rip == (DWORD64)&nested_inner_fault) {
        context->Rip = (DWORD64)&nested_inner_resume;
        return EXCEPTION_CONTINUE_EXECUTION;
    }
    failure = 1;
    return EXCEPTION_CONTINUE_SEARCH;
}

int main(void) {
    code = VirtualAlloc(NULL, 4096, MEM_COMMIT | MEM_RESERVE,
                        PAGE_EXECUTE_READWRITE);
    if (!code) {
        return 2;
    }
    const unsigned char body[] = {
        0xb8, 0x11, 0x00, 0x00, 0x00,
        0xc3,
    };
    memcpy(code, body, sizeof(body));
    FlushInstructionCache(GetCurrentProcess(), code, sizeof(body));
    if (((generated_fn)code)() != 0x11) {
        return 3;
    }

    PVOID handler = AddVectoredExceptionHandler(1, handle_exception);
    if (!handler) {
        return 4;
    }
    int result = nested_outer();
    RemoveVectoredExceptionHandler(handler);
    VirtualFree(code, 0, MEM_RELEASE);
    return !failure && exceptions == 2 && result == 0x44 ? 67 : 5;
}
