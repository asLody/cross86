#include <windows.h>

extern int divide_by_zero(void);

int main(void) {
    __try {
        return divide_by_zero();
    } __except (GetExceptionCode() == EXCEPTION_INT_DIVIDE_BY_ZERO
                    ? EXCEPTION_EXECUTE_HANDLER
                    : EXCEPTION_CONTINUE_SEARCH) {
        return 42;
    }
}
