#include <stdint.h>
#include <windows.h>

#define TF (1u << 8)

extern int tf_control_flow(unsigned char *buffer);
extern int tf_fault_priority(uint32_t divisor);
extern int tf_breakpoint_priority(void);

extern unsigned char tf_after_move[];
extern unsigned char tf_after_add[];
extern unsigned char tf_after_cmp[];
extern unsigned char tf_after_jcc[];
extern unsigned char tf_taken[];
extern unsigned char tf_subroutine[];
extern unsigned char tf_before_ret[];
extern unsigned char tf_after_call[];
extern unsigned char tf_fault_instruction[];
extern unsigned char tf_fault_recovered[];
extern unsigned char tf_fault_after_move[];
extern unsigned char tf_breakpoint[];
extern unsigned char tf_after_breakpoint[];
extern unsigned char tf_after_nop[];

enum {
    PHASE_CONTROL = 1,
    PHASE_FAULT = 2,
    PHASE_BREAKPOINT = 3,
};

static volatile LONG phase;
static volatile LONG step_index;
static volatile LONG failure;

static uintptr_t control_eip(LONG index)
{
    static unsigned char *const expected[] = {
        tf_after_move, tf_after_add, tf_after_cmp, tf_after_jcc,
        tf_taken, tf_subroutine, tf_before_ret, tf_after_call,
    };
    if (index < 0 || index >= (LONG)(sizeof(expected) / sizeof(expected[0])))
        return 0;
    return (uintptr_t)expected[index];
}

static LONG WINAPI exception_handler(EXCEPTION_POINTERS *pointers)
{
    EXCEPTION_RECORD *record = pointers->ExceptionRecord;
    CONTEXT *context = pointers->ContextRecord;
    uintptr_t eip = context->Eip;
    uintptr_t address = (uintptr_t)record->ExceptionAddress;

    if (phase == PHASE_CONTROL && record->ExceptionCode == EXCEPTION_SINGLE_STEP) {
        LONG index = step_index;
        uintptr_t expected = control_eip(index);
        if (!expected || eip != expected || address != expected) {
            failure = 100 + index;
            context->EFlags &= ~TF;
        } else {
            step_index = index + 1;
            if (control_eip(index + 1))
                context->EFlags |= TF;
            else
                context->EFlags &= ~TF;
        }
        return EXCEPTION_CONTINUE_EXECUTION;
    }

    if (phase == PHASE_FAULT && step_index == 0 &&
        record->ExceptionCode == EXCEPTION_INT_DIVIDE_BY_ZERO &&
        eip == (uintptr_t)tf_fault_instruction &&
        address == (uintptr_t)tf_fault_instruction) {
        step_index = 1;
        context->Eip = (DWORD)(uintptr_t)tf_fault_recovered;
        context->EFlags |= TF;
        return EXCEPTION_CONTINUE_EXECUTION;
    }
    if (phase == PHASE_FAULT && step_index == 1 &&
        record->ExceptionCode == EXCEPTION_SINGLE_STEP &&
        eip == (uintptr_t)tf_fault_after_move &&
        address == (uintptr_t)tf_fault_after_move) {
        step_index = 2;
        context->EFlags &= ~TF;
        return EXCEPTION_CONTINUE_EXECUTION;
    }

    if (phase == PHASE_BREAKPOINT && step_index == 0 &&
        record->ExceptionCode == EXCEPTION_BREAKPOINT &&
        address == (uintptr_t)tf_breakpoint) {
        step_index = 1;
        context->Eip = (DWORD)(uintptr_t)tf_after_breakpoint;
        context->EFlags |= TF;
        return EXCEPTION_CONTINUE_EXECUTION;
    }
    if (phase == PHASE_BREAKPOINT && step_index == 1 &&
        record->ExceptionCode == EXCEPTION_SINGLE_STEP &&
        eip == (uintptr_t)tf_after_nop &&
        address == (uintptr_t)tf_after_nop) {
        step_index = 2;
        context->EFlags &= ~TF;
        return EXCEPTION_CONTINUE_EXECUTION;
    }

    failure = 200 + phase;
    context->EFlags &= ~TF;
    return EXCEPTION_CONTINUE_SEARCH;
}

static void begin_phase(LONG next_phase)
{
    phase = next_phase;
    step_index = 0;
    failure = 0;
}

int main(void)
{
    PVOID handler = AddVectoredExceptionHandler(1, exception_handler);
    if (!handler)
        return 2;

    unsigned char buffer[1] = {0};
    begin_phase(PHASE_CONTROL);
    if (tf_control_flow(buffer) != 4)
        return 9;
    if (buffer[0] != 0x5a)
        return 8;
    if (failure)
        return failure & 0xff;
    if (step_index != 8)
        return 30 + step_index;

    begin_phase(PHASE_FAULT);
    if (tf_fault_priority(0) != 42)
        return 10;
    if (failure)
        return 20 + (failure & 15);
    if (step_index != 2)
        return 40 + step_index;

    begin_phase(PHASE_BREAKPOINT);
    if (tf_breakpoint_priority() != 0)
        return 50;
    if (failure)
        return 55 + (failure & 7);
    if (step_index != 2)
        return 65 + step_index;

    RemoveVectoredExceptionHandler(handler);
    return 76;
}
