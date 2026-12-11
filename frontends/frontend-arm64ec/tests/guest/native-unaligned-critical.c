#include <stdint.h>
#include <windows.h>

int main(void) {
    _Alignas(16) uint8_t bytes[sizeof(CRITICAL_SECTION) + 16] = {0};
    CRITICAL_SECTION *critical = (CRITICAL_SECTION *)(bytes + 5);

    InitializeCriticalSection(critical);
    EnterCriticalSection(critical);
    if (!TryEnterCriticalSection(critical)) {
        return 2;
    }
    LeaveCriticalSection(critical);
    LeaveCriticalSection(critical);
    DeleteCriticalSection(critical);
    return 83;
}
