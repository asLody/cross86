#include <stdint.h>
#include <windows.h>

__declspec(noinline) static int target(void) {
    return 7;
}

int main(void) {
    uintptr_t address = (uintptr_t)&target + (UINT64_C(1) << 30);
    __try {
        return ((int (*)(void))address)() == 7 ? 2 : 3;
    } __except (GetExceptionCode() == EXCEPTION_ACCESS_VIOLATION
                    ? EXCEPTION_EXECUTE_HANDLER
                    : EXCEPTION_CONTINUE_SEARCH) {
        return 82;
    }
}
