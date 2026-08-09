#include <stdio.h>
#include <windows.h>

typedef int (*generated_fn)(void);
typedef void *(__cdecl *native_memcpy_fn)(void *, const void *, size_t);

int main(void) {
    unsigned char *code = VirtualAlloc(NULL, 4096, MEM_COMMIT | MEM_RESERVE,
                                      PAGE_EXECUTE_READWRITE);
    if (!code) {
        return 2;
    }

    const unsigned char body[] = {
        0xb8, 0x11, 0x00, 0x00, 0x00, /* mov eax, 0x11 */
        0xc3,                         /* ret */
    };
    for (unsigned int index = 0; index < sizeof(body); ++index) {
        code[index] = body[index];
    }
    FlushInstructionCache(GetCurrentProcess(), code, sizeof(body));

    generated_fn run = (generated_fn)code;
    int before = run();

    HMODULE ucrt = GetModuleHandleW(L"ucrtbase.dll");
    native_memcpy_fn native_memcpy =
        ucrt ? (native_memcpy_fn)GetProcAddress(ucrt, "memcpy") : NULL;
    if (!native_memcpy) {
        return 3;
    }
    const unsigned char replacement = 0x22;
    native_memcpy(code + 1, &replacement, 1);
    FlushInstructionCache(GetCurrentProcess(), code, sizeof(body));
    int after = run();

    printf("native-smc before=%x after=%x\n", before, after);
    VirtualFree(code, 0, MEM_RELEASE);
    return before == 0x11 && after == 0x22 ? 47 : 4;
}
