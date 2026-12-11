#include <windows.h>

__declspec(noinline) static int read_null(void) {
    volatile int *address = NULL;
    return *address;
}

int main(void) {
    __try {
        return read_null();
    } __except (GetExceptionCode() == EXCEPTION_ACCESS_VIOLATION
                    ? EXCEPTION_EXECUTE_HANDLER
                    : EXCEPTION_CONTINUE_SEARCH) {
        return 41;
    }
}
