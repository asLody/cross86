#include <stdint.h>
#include <windows.h>

extern void xsave_fault_run(void *area);
extern void xrstor_fault_run(void *area);
extern void fxsave_fault_run(void *area);
extern void fxrstor_fault_run(void *area);
extern char xsave_fault_instruction;
extern char xrstor_fault_instruction;
extern char fxsave_fault_instruction;
extern char fxrstor_fault_instruction;

static uint8_t *protected_page;
static uintptr_t instruction;
static ULONG_PTR expected_address;
static volatile LONG faults;
static volatile LONG access;
static volatile ULONG_PTR address;
static volatile LONG expected_access;
static uint64_t *repair_xcomp;

static LONG CALLBACK handle_fault(EXCEPTION_POINTERS *pointers) {
    CONTEXT *context = pointers->ContextRecord;
    EXCEPTION_RECORD *record = pointers->ExceptionRecord;
    if (record->ExceptionCode != EXCEPTION_ACCESS_VIOLATION ||
        context->Rip != instruction ||
        record->NumberParameters != 2) {
        return EXCEPTION_CONTINUE_SEARCH;
    }
    access = (LONG)record->ExceptionInformation[0];
    address = record->ExceptionInformation[1];
    if (repair_xcomp) {
        *repair_xcomp = 0;
        repair_xcomp = NULL;
    }
    InterlockedIncrement(&faults);
    DWORD old;
    VirtualProtect(protected_page, 4096, PAGE_READWRITE, &old);
    return EXCEPTION_CONTINUE_EXECUTION;
}

static int run_case(uint8_t *pages, void (*operation)(void *),
                    char *fault_instruction, size_t fault_offset,
                    DWORD protection, LONG fault_access) {
    protected_page = pages + 4096;
    instruction = (uintptr_t)fault_instruction;
    expected_address = (ULONG_PTR)(protected_page - 256 + fault_offset);
    expected_access = fault_access;
    faults = 0;
    access = -1;
    address = 0;
    DWORD old;
    if (!VirtualProtect(protected_page, 4096, protection, &old)) {
        return 0;
    }
    operation(protected_page - 256);
    return faults == 1 && access == expected_access && address == expected_address;
}

static int run_xrstor_init_case(uint8_t *pages) {
    uint8_t *area = pages + 4096 - 0x240;
    *(uint64_t *)(area + 0x200) = 0;
    *(uint64_t *)(area + 0x208) = 0;
    protected_page = pages + 4096;
    instruction = (uintptr_t)&xrstor_fault_instruction;
    faults = 0;
    DWORD old;
    if (!VirtualProtect(protected_page, 4096, PAGE_NOACCESS, &old)) {
        return 0;
    }
    xrstor_fault_run(area);
    VirtualProtect(protected_page, 4096, PAGE_READWRITE, &old);
    return faults == 0;
}

static int run_xrstor_header_priority_case(uint8_t *pages) {
    uint8_t *area = pages + 4096 - 0x240;
    *(uint64_t *)(area + 0x200) = 4;
    *(uint64_t *)(area + 0x208) = 1;
    repair_xcomp = (uint64_t *)(area + 0x208);
    protected_page = pages + 4096;
    instruction = (uintptr_t)&xrstor_fault_instruction;
    faults = 0;
    access = -1;
    address = 0;
    DWORD old;
    if (!VirtualProtect(protected_page, 4096, PAGE_NOACCESS, &old)) {
        return 0;
    }
    xrstor_fault_run(area);
    return faults == 1 && access == 0 &&
           address == (ULONG_PTR)protected_page;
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
    if (!run_case(pages, xsave_fault_run, &xsave_fault_instruction, 831,
                  PAGE_NOACCESS, 0)) return 11;
    if (!run_case(pages, xsave_fault_run, &xsave_fault_instruction, 831,
                  PAGE_READONLY, 1)) return 12;
    if (!run_case(pages, xrstor_fault_run, &xrstor_fault_instruction, 512,
                  PAGE_NOACCESS, 0)) return 13;
    if (!run_case(pages, fxsave_fault_run, &fxsave_fault_instruction, 511,
                  PAGE_NOACCESS, 0)) return 14;
    if (!run_case(pages, fxsave_fault_run, &fxsave_fault_instruction, 511,
                  PAGE_READONLY, 1)) return 15;
    if (!run_case(pages, fxrstor_fault_run, &fxrstor_fault_instruction, 256,
                  PAGE_NOACCESS, 0)) return 16;
    if (!run_xrstor_init_case(pages)) return 17;
    if (!run_xrstor_header_priority_case(pages)) return 18;

    RemoveVectoredExceptionHandler(handler);
    VirtualFree(pages, 0, MEM_RELEASE);
    return 90;
}
