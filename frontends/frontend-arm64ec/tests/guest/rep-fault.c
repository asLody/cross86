#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <windows.h>

extern void rep_movs_fault(const void *source, void *destination, size_t count);
extern char rep_movs_fault_ip;

static unsigned char *source_page;
static unsigned char *destination;
static LONG faults;
static DWORD64 observed_rsi;
static DWORD64 observed_rdi;
static DWORD64 observed_rcx;

static LONG CALLBACK handle_fault(EXCEPTION_POINTERS *exception) {
    CONTEXT *context = exception->ContextRecord;
    EXCEPTION_RECORD *record = exception->ExceptionRecord;
    if (record->ExceptionCode != EXCEPTION_ACCESS_VIOLATION ||
        context->Rip != (DWORD64)&rep_movs_fault_ip ||
        InterlockedIncrement(&faults) != 1) {
        return EXCEPTION_CONTINUE_SEARCH;
    }
    observed_rsi = context->Rsi;
    observed_rdi = context->Rdi;
    observed_rcx = context->Rcx;

    DWORD old_protection;
    if (!VirtualProtect(source_page + 4096, 4096, PAGE_READWRITE,
                        &old_protection)) {
        return EXCEPTION_CONTINUE_SEARCH;
    }
    return EXCEPTION_CONTINUE_EXECUTION;
}

int main(void) {
    source_page = VirtualAlloc(NULL, 8192, MEM_RESERVE | MEM_COMMIT,
                               PAGE_READWRITE);
    destination = VirtualAlloc(NULL, 4096, MEM_RESERVE | MEM_COMMIT,
                               PAGE_READWRITE);
    if (!source_page || !destination) {
        return 2;
    }

    unsigned char *source = source_page + 4096 - 2;
    source[0] = 0x11;
    source[1] = 0x22;
    source[2] = 0x33;
    source[3] = 0x44;
    DWORD old_protection;
    if (!VirtualProtect(source_page + 4096, 4096, PAGE_NOACCESS,
                        &old_protection)) {
        return 3;
    }

    PVOID handler = AddVectoredExceptionHandler(1, handle_fault);
    if (!handler) {
        return 4;
    }
    rep_movs_fault(source, destination, 4);
    RemoveVectoredExceptionHandler(handler);

    static const unsigned char expected[] = {0x11, 0x22, 0x33, 0x44};
    if (faults != 1 || observed_rsi != (DWORD64)(source + 2) ||
        observed_rdi != (DWORD64)(destination + 2) || observed_rcx != 2 ||
        memcmp(destination, expected, sizeof(expected)) != 0) {
        fprintf(stderr,
                "rep fault mismatch: faults=%ld rsi=%llx/%llx rdi=%llx/%llx "
                "rcx=%llx bytes=%02x%02x%02x%02x\n",
                faults, observed_rsi, (DWORD64)(source + 2), observed_rdi,
                (DWORD64)(destination + 2), observed_rcx, destination[0],
                destination[1], destination[2], destination[3]);
        return 5;
    }
    return 65;
}
