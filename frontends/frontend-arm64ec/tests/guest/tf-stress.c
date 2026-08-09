#include <stdint.h>
#include <windows.h>

#define TF (1u << 8)

extern int tf_control_flow(unsigned char *buffer);
extern int tf_fault_priority(uint64_t divisor);
extern int tf_breakpoint_priority(void);

extern unsigned char tf_after_move[];
extern unsigned char tf_after_add[];
extern unsigned char tf_after_cmp[];
extern unsigned char tf_after_jcc[];
extern unsigned char tf_taken[];
extern unsigned char tf_subroutine[];
extern unsigned char tf_before_ret[];
extern unsigned char tf_after_call[];
extern unsigned char tf_after_rep[];
extern unsigned char tf_div_instruction[];
extern unsigned char tf_after_div[];
extern unsigned char tf_after_recovery[];
extern unsigned char tf_int3_instruction[];
extern unsigned char tf_after_int3[];
extern unsigned char tf_after_nop[];

enum {
    PHASE_CONTROL = 1,
    PHASE_FAULT = 2,
    PHASE_BREAKPOINT = 3,
};

static volatile LONG phase;
static volatile LONG step_index;
static volatile LONG failure;

static uintptr_t control_rip(LONG index) {
    static unsigned char *const expected[] = {
        tf_after_move, tf_after_add,  tf_after_cmp,
        tf_after_jcc,  tf_taken,      tf_subroutine,
        tf_before_ret, tf_after_call, tf_after_rep,
    };
    if (index < 0 || index >= (LONG)(sizeof(expected) / sizeof(expected[0]))) {
        return 0;
    }
    return (uintptr_t)expected[index];
}

static LONG WINAPI exception_handler(EXCEPTION_POINTERS *pointers) {
    EXCEPTION_RECORD *record = pointers->ExceptionRecord;
    CONTEXT *context = pointers->ContextRecord;
    uintptr_t rip = (uintptr_t)context->Rip;
    uintptr_t address = (uintptr_t)record->ExceptionAddress;

    if (phase == PHASE_CONTROL &&
        record->ExceptionCode == EXCEPTION_SINGLE_STEP) {
        LONG index = step_index;
        uintptr_t expected = control_rip(index);
        if (!expected || rip != expected || address != expected) {
            failure = 100 + index;
            context->EFlags &= ~TF;
        } else {
            step_index = index + 1;
            if (control_rip(index + 1)) {
                context->EFlags |= TF;
            } else {
                context->EFlags &= ~TF;
            }
        }
        return EXCEPTION_CONTINUE_EXECUTION;
    }

    if (phase == PHASE_FAULT && step_index == 0 &&
        record->ExceptionCode == EXCEPTION_INT_DIVIDE_BY_ZERO &&
        rip == (uintptr_t)tf_div_instruction &&
        address == (uintptr_t)tf_div_instruction) {
        step_index = 1;
        context->Rip = (DWORD64)(uintptr_t)tf_after_div;
        context->EFlags |= TF;
        return EXCEPTION_CONTINUE_EXECUTION;
    }
    if (phase == PHASE_FAULT && step_index == 1 &&
        record->ExceptionCode == EXCEPTION_SINGLE_STEP &&
        rip == (uintptr_t)tf_after_recovery &&
        address == (uintptr_t)tf_after_recovery) {
        step_index = 2;
        context->EFlags &= ~TF;
        return EXCEPTION_CONTINUE_EXECUTION;
    }

    if (phase == PHASE_BREAKPOINT && step_index == 0 &&
        record->ExceptionCode == EXCEPTION_BREAKPOINT &&
        rip == (uintptr_t)tf_int3_instruction &&
        address == (uintptr_t)tf_int3_instruction) {
        step_index = 1;
        context->Rip = (DWORD64)(uintptr_t)tf_after_int3;
        context->EFlags |= TF;
        return EXCEPTION_CONTINUE_EXECUTION;
    }
    if (phase == PHASE_BREAKPOINT && step_index == 1 &&
        record->ExceptionCode == EXCEPTION_SINGLE_STEP &&
        rip == (uintptr_t)tf_after_nop &&
        address == (uintptr_t)tf_after_nop) {
        step_index = 2;
        context->EFlags &= ~TF;
        return EXCEPTION_CONTINUE_EXECUTION;
    }

    failure = 200 + phase;
    context->EFlags &= ~TF;
    return EXCEPTION_CONTINUE_SEARCH;
}

static void begin_phase(LONG next_phase) {
    phase = next_phase;
    step_index = 0;
    failure = 0;
}

int main(void) {
    PVOID handler = AddVectoredExceptionHandler(1, exception_handler);
    if (!handler) {
        return 2;
    }

    unsigned char buffer[8] = {0};
    begin_phase(PHASE_CONTROL);
    int control_result = tf_control_flow(buffer);
    if (failure || step_index != 9 || control_result != 4) {
        return 3;
    }
    for (unsigned int index = 0; index < 7; ++index) {
        if (buffer[index] != 0x5a) {
            return 4;
        }
    }

    begin_phase(PHASE_FAULT);
    int fault_result = tf_fault_priority(0);
    if (failure || step_index != 2 || fault_result != 42) {
        return 5;
    }

    begin_phase(PHASE_BREAKPOINT);
    int breakpoint_result = tf_breakpoint_priority();
    if (failure || step_index != 2 || breakpoint_result != 0) {
        return 6;
    }

    RemoveVectoredExceptionHandler(handler);
    return 60;
}
