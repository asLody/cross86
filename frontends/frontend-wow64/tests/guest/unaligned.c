#include <windows.h>
#include <stdint.h>

static unsigned char *memory;
static volatile LONG handled;
static volatile ULONG_PTR expected_start;
static volatile ULONG_PTR expected_write;

static LONG CALLBACK access_handler(EXCEPTION_POINTERS *pointers)
{
    EXCEPTION_RECORD *record = pointers->ExceptionRecord;
    DWORD old;
    if (record->ExceptionCode != EXCEPTION_ACCESS_VIOLATION ||
        record->NumberParameters < 2 ||
        record->ExceptionInformation[0] != expected_write ||
        record->ExceptionInformation[1] < expected_start ||
        record->ExceptionInformation[1] >= expected_start + 4)
        return EXCEPTION_CONTINUE_SEARCH;
    if (!VirtualProtect(memory + 4096, 4096, PAGE_READWRITE, &old))
        return EXCEPTION_CONTINUE_SEARCH;
    InterlockedIncrement(&handled);
    return EXCEPTION_CONTINUE_EXECUTION;
}

__attribute__((noinline)) static uint32_t load32(volatile uint32_t *pointer)
{
    return *pointer;
}

__attribute__((noinline)) static void store32(volatile uint32_t *pointer, uint32_t value)
{
    *pointer = value;
}

int main(void)
{
    DWORD old;
    PVOID handler;
    volatile uint32_t *pointer;
    memory = VirtualAlloc(NULL, 8192, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
    if (!memory) return 1;
    handler = AddVectoredExceptionHandler(1, access_handler);
    if (!handler) return 2;
    for (unsigned repeat = 0; repeat < 1000; repeat++) {
        for (unsigned offset = 1; offset < 8; offset++) {
            uint32_t value = 0x12345678 ^ repeat ^ offset;
            pointer = (volatile uint32_t *)(memory + offset);
            store32(pointer, value);
            if (load32(pointer) != value) return 3;
        }
    }
    pointer = (volatile uint32_t *)(memory + 4095);
    store32(pointer, 0xdeadbeef);
    expected_start = (ULONG_PTR)pointer;
    expected_write = 0;
    if (!VirtualProtect(memory + 4096, 4096, PAGE_NOACCESS, &old)) return 4;
    if (load32(pointer) != 0xdeadbeef || handled != 1) return 5;
    expected_write = 1;
    if (!VirtualProtect(memory + 4096, 4096, PAGE_NOACCESS, &old)) return 6;
    store32(pointer, 0xabcdef12);
    if (load32(pointer) != 0xabcdef12 || handled != 2) return 7;
    RemoveVectoredExceptionHandler(handler);
    VirtualFree(memory, 0, MEM_RELEASE);
    return 78;
}
