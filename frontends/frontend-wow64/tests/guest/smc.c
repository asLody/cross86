#include <windows.h>

static void write_return(unsigned char *code, unsigned char value)
{
    code[0] = 0xb8;
    code[1] = value;
    code[2] = 0;
    code[3] = 0;
    code[4] = 0;
    code[5] = 0xc3;
}

int main(void)
{
    unsigned char *code = VirtualAlloc(
        NULL, 6, MEM_COMMIT | MEM_RESERVE, PAGE_EXECUTE_READWRITE);
    int (*operation)(void);

    if (!code)
        return 1;
    operation = (int (*)(void))code;
    write_return(code, 11);
    FlushInstructionCache(GetCurrentProcess(), code, 6);
    if (operation() != 11)
        return 2;

    write_return(code, 22);
    FlushInstructionCache(GetCurrentProcess(), code, 6);
    if (operation() != 22)
        return 3;

    VirtualFree(code, 0, MEM_RELEASE);
    return 73;
}
