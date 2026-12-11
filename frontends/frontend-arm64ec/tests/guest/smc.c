#include <stdio.h>
#include <windows.h>

typedef int (*generated_fn)(void);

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

    code[1] = 0x22;
    FlushInstructionCache(GetCurrentProcess(), code, sizeof(body));
    int after = run();

    printf("smc before=%x after=%x\n", before, after);
    VirtualFree(code, 0, MEM_RELEASE);
    return before == 0x11 && after == 0x22 ? 44 : 3;
}
