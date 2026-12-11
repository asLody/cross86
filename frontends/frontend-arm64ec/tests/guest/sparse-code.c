#include <stdint.h>
#include <string.h>
#include <windows.h>

typedef int (*code_fn)(void);

int main(void) {
    static const uintptr_t candidates[] = {
        UINT64_C(0x0000700000000000),
        UINT64_C(0x0000600000000000),
        UINT64_C(0x0000500000000000),
    };
    static const unsigned char code[] = {
        0xb8, 0x46, 0x00, 0x00, 0x00, /* mov eax, 70 */
        0xc3,                         /* ret */
    };

    void *mapping = NULL;
    for (unsigned int i = 0; i < sizeof(candidates) / sizeof(candidates[0]); ++i) {
        mapping = VirtualAlloc((void *)candidates[i], 0x1000,
                               MEM_RESERVE | MEM_COMMIT,
                               PAGE_EXECUTE_READWRITE);
        if (mapping) {
            break;
        }
    }
    if (!mapping) {
        return 2;
    }
    memcpy(mapping, code, sizeof(code));
    FlushInstructionCache(GetCurrentProcess(), mapping, sizeof(code));
    int result = ((code_fn)mapping)();
    VirtualFree(mapping, 0, MEM_RELEASE);
    return result;
}
