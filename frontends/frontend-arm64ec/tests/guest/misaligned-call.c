#include <stdint.h>
#include <windows.h>

typedef DWORD(WINAPI *thread_id_fn)(void);

extern DWORD misaligned_native_call(thread_id_fn function);

int main(void) {
    DWORD expected = GetCurrentThreadId();
    DWORD actual = misaligned_native_call(GetCurrentThreadId);
    return expected != 0 && actual == expected ? 56 : 2;
}
