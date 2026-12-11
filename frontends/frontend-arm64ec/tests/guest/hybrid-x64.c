#include <windows.h>

__declspec(noinline) int x64_component(void) {
    return GetCurrentThreadId() != 0 ? 0x1234 : 0;
}
