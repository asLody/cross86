#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <windows.h>

extern void rep_movs_fault(const void *source, void *destination, size_t count);
extern char rep_movs_fault_ip;
extern void rep_scas_fault(const void *address, size_t count,
                           uint64_t *final_address, uint64_t *final_count);
extern char rep_scas_fault_ip;
extern uint64_t rep_lods_fault(const void *address, size_t count);
extern char rep_lods_fault_ip;
extern uint64_t rep_stos_fault(void *address, size_t count, unsigned char value);
extern char rep_stos_fault_ip;
extern uint64_t rep_cmps_fault(const void *source, const void *destination,
                               size_t count);
extern char rep_cmps_fault_ip;

static unsigned char *source_page;
static unsigned char *destination;
static LONG faults;
static DWORD64 observed_rsi;
static DWORD64 observed_rdi;
static DWORD64 observed_rcx;
static DWORD64 scan_rdi;
static DWORD64 scan_rcx;
static DWORD scan_eflags;
static DWORD64 lods_rsi;
static DWORD64 lods_rcx;
static DWORD64 lods_rax;
static DWORD64 stos_rdi;
static DWORD64 stos_rcx;
static DWORD64 cmps_rsi;
static DWORD64 cmps_rdi;
static DWORD64 cmps_rcx;
static DWORD cmps_eflags;
static volatile LONG phase;
static DWORD64 observed_rip[5];

static LONG CALLBACK handle_fault(EXCEPTION_POINTERS *exception) {
    CONTEXT *context = exception->ContextRecord;
    EXCEPTION_RECORD *record = exception->ExceptionRecord;
    if (record->ExceptionCode != EXCEPTION_ACCESS_VIOLATION) {
        return EXCEPTION_CONTINUE_SEARCH;
    }
    LONG fault = InterlockedIncrement(&faults);
    if (phase == 1) {
        observed_rip[0] = context->Rip;
        observed_rsi = context->Rsi;
        observed_rdi = context->Rdi;
        observed_rcx = context->Rcx;
    } else if (phase == 2) {
        observed_rip[1] = context->Rip;
        scan_rdi = context->Rdi;
        scan_rcx = context->Rcx;
        scan_eflags = context->EFlags;
    } else if (phase == 3) {
        observed_rip[2] = context->Rip;
        lods_rsi = context->Rsi;
        lods_rcx = context->Rcx;
        lods_rax = context->Rax;
    } else if (phase == 4) {
        observed_rip[3] = context->Rip;
        stos_rdi = context->Rdi;
        stos_rcx = context->Rcx;
    } else if (phase == 5) {
        observed_rip[4] = context->Rip;
        cmps_rsi = context->Rsi;
        cmps_rdi = context->Rdi;
        cmps_rcx = context->Rcx;
        cmps_eflags = context->EFlags;
    } else {
        return EXCEPTION_CONTINUE_SEARCH;
    }

    DWORD old_protection;
    void *page = fault == 4 ? destination + 4096 : source_page + 4096;
    if (!VirtualProtect(page, 4096, PAGE_READWRITE,
                        &old_protection)) {
        return EXCEPTION_CONTINUE_SEARCH;
    }
    return EXCEPTION_CONTINUE_EXECUTION;
}

int main(void) {
    source_page = VirtualAlloc(NULL, 8192, MEM_RESERVE | MEM_COMMIT,
                               PAGE_READWRITE);
    destination = VirtualAlloc(NULL, 8192, MEM_RESERVE | MEM_COMMIT,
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
    phase = 1;
    rep_movs_fault(source, destination, 4);
    static const unsigned char expected[] = {0x11, 0x22, 0x33, 0x44};
    if (faults != 1 || observed_rip[0] != (DWORD64)&rep_movs_fault_ip ||
        observed_rsi != (DWORD64)(source + 2) ||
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

    source[0] = 0x41;
    source[1] = 0x42;
    source[2] = 0;
    source[3] = 0x43;
    if (!VirtualProtect(source_page + 4096, 4096, PAGE_NOACCESS,
                        &old_protection)) {
        return 6;
    }
    uint64_t final_address = 0;
    uint64_t final_count = 0;
    phase = 2;
    rep_scas_fault(source, 4, &final_address, &final_count);
    if (faults != 2 || observed_rip[1] != (DWORD64)&rep_scas_fault_ip ||
        scan_rdi != (DWORD64)(source + 2) || scan_rcx != 2 ||
        (scan_eflags & 0x8d5) != 0x81 ||
        final_address != (DWORD64)(source + 3) || final_count != 1) {
        fprintf(stderr,
                "scas fault mismatch: faults=%ld rdi=%llx/%llx rcx=%llx "
                "eflags=%lx final=%llx/%llx\n",
                faults, scan_rdi, (DWORD64)(source + 2), scan_rcx,
                scan_eflags, final_address, final_count);
        return 7;
    }

    source[0] = 0x11;
    source[1] = 0x22;
    source[2] = 0x33;
    source[3] = 0x44;
    if (!VirtualProtect(source_page + 4096, 4096, PAGE_NOACCESS,
                        &old_protection)) {
        return 8;
    }
    phase = 3;
    uint64_t lods_count = rep_lods_fault(source, 4);
    if (faults != 3 || observed_rip[2] != (DWORD64)&rep_lods_fault_ip ||
        lods_rsi != (DWORD64)(source + 2) || lods_rcx != 2 ||
        lods_rax != 0x1122334455667788ull || lods_count != 0) {
        fprintf(stderr,
                "lods fault mismatch: faults=%ld rsi=%llx/%llx rcx=%llx "
                "rax=%llx final=%llx\n",
                faults, lods_rsi, (DWORD64)(source + 2), lods_rcx, lods_rax,
                lods_count);
        return 9;
    }

    unsigned char *store = destination + 4096 - 2;
    if (!VirtualProtect(destination + 4096, 4096, PAGE_NOACCESS,
                        &old_protection)) {
        return 10;
    }
    phase = 4;
    uint64_t stos_count = rep_stos_fault(store, 4, 0x5a);
    if (faults != 4 || observed_rip[3] != (DWORD64)&rep_stos_fault_ip ||
        stos_rdi != (DWORD64)(store + 2) || stos_rcx != 2 ||
        stos_count != 0 || store[0] != 0x5a || store[1] != 0x5a ||
        store[2] != 0x5a || store[3] != 0x5a) {
        fprintf(stderr,
                "stos fault mismatch: faults=%ld rdi=%llx/%llx rcx=%llx "
                "final=%llx\n",
                faults, stos_rdi, (DWORD64)(store + 2), stos_rcx, stos_count);
        return 11;
    }

    memcpy(destination, source, 4);
    if (!VirtualProtect(source_page + 4096, 4096, PAGE_NOACCESS,
                        &old_protection)) {
        return 12;
    }
    phase = 5;
    uint64_t cmps_count = rep_cmps_fault(source, destination, 4);
    RemoveVectoredExceptionHandler(handler);
    if (faults != 5 || observed_rip[4] != (DWORD64)&rep_cmps_fault_ip ||
        cmps_rsi != (DWORD64)(source + 2) ||
        cmps_rdi != (DWORD64)(destination + 2) || cmps_rcx != 2 ||
        (cmps_eflags & 0x8d5) != 0x40 ||
        cmps_count != 0) {
        fprintf(stderr,
                "cmps fault mismatch: faults=%ld rsi=%llx/%llx rdi=%llx/%llx "
                "rcx=%llx eflags=%lx final=%llx\n",
                faults, cmps_rsi, (DWORD64)(source + 2), cmps_rdi,
                (DWORD64)(destination + 2), cmps_rcx, cmps_eflags, cmps_count);
        return 13;
    }
    return 65;
}
