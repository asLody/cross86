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
        0xc6, 0x05, 0x01, 0x00, 0x00, 0x00, 0x22, /* mov byte [rip+1], 0x22 */
        0xb8, 0x11, 0x00, 0x00, 0x00,             /* mov eax, 0x11 */
        0xc3,                                     /* ret */
    };
    for (unsigned int index = 0; index < sizeof(body); ++index) {
        code[index] = body[index];
    }
    FlushInstructionCache(GetCurrentProcess(), code, sizeof(body));

    int value = ((generated_fn)code)();
    printf("inline-smc value=%x\n", value);
    VirtualFree(code, 0, MEM_RELEASE);
    return value == 0x22 ? 45 : 3;
}
