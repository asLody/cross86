#include <stdio.h>
#include <stdint.h>
#include <string.h>
#include <windows.h>

extern LONG direct_nt_query_system_time(unsigned int syscall_id, LARGE_INTEGER *time);

static int query_system_time_syscall_id(unsigned int *syscall_id) {
    HMODULE ntdll = GetModuleHandleW(L"ntdll.dll");
    const uint8_t *stub =
        (const uint8_t *)GetProcAddress(ntdll, "NtQuerySystemTime");
    if (!stub) {
        return 0;
    }
    for (size_t offset = 0; offset + 5 <= 32; ++offset) {
        if (stub[offset] != 0xb8) {
            continue;
        }
        memcpy(syscall_id, stub + offset + 1, sizeof(*syscall_id));
        return 1;
    }
    return 0;
}

int main(void) {
    LARGE_INTEGER time = {0};
    unsigned int syscall_id;
    if (!query_system_time_syscall_id(&syscall_id)) {
        return 3;
    }

    LONG status = direct_nt_query_system_time(syscall_id, &time);
    printf("syscall id=%x status=%08lx time=%lld\n", syscall_id, status,
           time.QuadPart);
    return status >= 0 && time.QuadPart != 0 ? 43 : 4;
}
