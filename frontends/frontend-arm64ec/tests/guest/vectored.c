#include <stdint.h>
#include <windows.h>

static volatile LONG handled;
static volatile LONG phase;

static const uintptr_t int2d_marker = 0x123456789abcdef0ull;

static LONG WINAPI breakpoint_handler(EXCEPTION_POINTERS *pointers) {
    EXCEPTION_RECORD *record = pointers->ExceptionRecord;
    CONTEXT *context = pointers->ContextRecord;
    uintptr_t address = (uintptr_t)record->ExceptionAddress;

    if (phase == 1 && record->ExceptionCode == EXCEPTION_BREAKPOINT &&
        record->NumberParameters == 1 && record->ExceptionInformation[0] == 0 &&
        context->Rip == address) {
        handled |= 1;
        context->Rip++;
        return EXCEPTION_CONTINUE_EXECUTION;
    }
    if (phase == 2 && record->ExceptionCode == EXCEPTION_SINGLE_STEP &&
        context->Rip == address) {
        handled |= 2;
        return EXCEPTION_CONTINUE_EXECUTION;
    }
    if (phase == 3 && record->ExceptionCode == EXCEPTION_BREAKPOINT &&
        record->NumberParameters == 1 &&
        record->ExceptionInformation[0] == int2d_marker &&
        context->Rip == address) {
        handled |= 4;
        return EXCEPTION_CONTINUE_EXECUTION;
    }
    if (phase == 4 && record->ExceptionCode == EXCEPTION_SINGLE_STEP &&
        context->Rip == address && !(context->EFlags & 0x100)) {
        handled |= 8;
        return EXCEPTION_CONTINUE_EXECUTION;
    }
    if (phase == 5) {
        handled |= 32;
        return EXCEPTION_CONTINUE_SEARCH;
    }
    return EXCEPTION_CONTINUE_SEARCH;
}

int main(void) {
    PVOID handler = AddVectoredExceptionHandler(1, breakpoint_handler);
    if (!handler) {
        return 2;
    }
    phase = 1;
    __asm__ volatile("int3");
    phase = 2;
    __asm__ volatile(".byte 0xf1");
    phase = 3;
    uint32_t resumed = 0;
    __asm__ volatile(
        "movq %1, %%rax\n\t"
        "int $0x2d\n\t"
        "incl %0"
        : "+r"(resumed)
        : "r"(int2d_marker)
        : "rax", "cc");
    if (resumed == 1) {
        handled |= 16;
    }
    phase = 4;
    __asm__ volatile(
        "pushfq\n\t"
        "orq $0x100, (%%rsp)\n\t"
        "popfq\n\t"
        "nop"
        :
        :
        : "cc", "memory");
    phase = 5;
    __asm__ volatile(
        "movl $1, %%eax\n\t"
        "int $0x2d\n\t"
        ".byte 0xfa"
        :
        :
        : "rax");
    RemoveVectoredExceptionHandler(handler);
    return handled == 31 ? 59 : 3;
}
