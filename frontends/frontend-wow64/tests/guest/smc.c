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

    /* Executable copy-on-write views must remain valid code and write targets. */
    {
        HANDLE mapping = CreateFileMappingW(INVALID_HANDLE_VALUE, NULL,
                                            PAGE_EXECUTE_READWRITE, 0, 4096, NULL);
        MEMORY_BASIC_INFORMATION info;

        if (!mapping)
            return 4;
        code = MapViewOfFile(mapping, FILE_MAP_COPY | FILE_MAP_EXECUTE, 0, 0, 4096);
        if (!code)
            return 5;
        if (!VirtualQuery(code, &info, sizeof(info)) ||
            (info.Protect & 0xff) != PAGE_EXECUTE_WRITECOPY)
            return 6;
        operation = (int (*)(void))code;
        write_return(code, 33);
        FlushInstructionCache(GetCurrentProcess(), code, 6);
        if (operation() != 33)
            return 7;
        write_return(code, 44);
        FlushInstructionCache(GetCurrentProcess(), code, 6);
        if (operation() != 44)
            return 8;
        UnmapViewOfFile(code);
        CloseHandle(mapping);
    }
    return 73;
}
