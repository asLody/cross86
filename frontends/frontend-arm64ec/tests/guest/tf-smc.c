#include <stdint.h>
#include <string.h>
#include <windows.h>

#define TF (1u << 8)

typedef int (*generated_fn)(void);

static unsigned char *code_page;
static volatile LONG step_index;
static volatile LONG failure;

static LONG WINAPI exception_handler(EXCEPTION_POINTERS *pointers) {
    EXCEPTION_RECORD *record = pointers->ExceptionRecord;
    CONTEXT *context = pointers->ContextRecord;
    LONG index = step_index;
    uintptr_t expected = (uintptr_t)code_page + (index == 0 ? 17 : 22);

    if (record->ExceptionCode != EXCEPTION_SINGLE_STEP || index >= 2 ||
        context->Rip != expected ||
        (uintptr_t)record->ExceptionAddress != expected) {
        failure = 1;
        context->EFlags &= ~TF;
        return EXCEPTION_CONTINUE_SEARCH;
    }

    step_index = index + 1;
    if (index == 0) {
        context->EFlags |= TF;
    } else {
        context->EFlags &= ~TF;
    }
    return EXCEPTION_CONTINUE_EXECUTION;
}

int main(void) {
    code_page = VirtualAlloc(NULL, 4096, MEM_COMMIT | MEM_RESERVE,
                             PAGE_EXECUTE_READWRITE);
    if (!code_page) {
        return 2;
    }

    const unsigned char body[] = {
        0x9c,                                     /* pushfq */
        0x48, 0x81, 0x0c, 0x24, 0x00, 0x01, 0x00, 0x00,
                                                  /* or qword [rsp], TF */
        0x9d,                                     /* popfq */
        0xc6, 0x05, 0x01, 0x00, 0x00, 0x00, 0x22,
                                                  /* mov byte [rip+1], 0x22 */
        0xb8, 0x11, 0x00, 0x00, 0x00,             /* mov eax, 0x11 */
        0xc3,                                     /* ret */
    };
    memcpy(code_page, body, sizeof(body));
    FlushInstructionCache(GetCurrentProcess(), code_page, sizeof(body));

    PVOID handler = AddVectoredExceptionHandler(1, exception_handler);
    if (!handler) {
        return 3;
    }
    int value = ((generated_fn)code_page)();
    RemoveVectoredExceptionHandler(handler);
    VirtualFree(code_page, 0, MEM_RELEASE);
    return !failure && step_index == 2 && value == 0x22 ? 62 : 4;
}
