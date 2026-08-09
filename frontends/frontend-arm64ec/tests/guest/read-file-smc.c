#include <stdio.h>
#include <windows.h>

typedef int (*generated_fn)(void);

static const unsigned char initial_code[] = {
    0xb8, 0x11, 0x00, 0x00, 0x00, /* mov eax, 0x11 */
    0xc3,                         /* ret */
};

static const unsigned char replacement_code[] = {
    0xb8, 0x22, 0x00, 0x00, 0x00, /* mov eax, 0x22 */
    0xc3,                         /* ret */
};

int main(void) {
    char path[MAX_PATH];
    char directory[MAX_PATH];
    if (!GetTempPathA(sizeof(directory), directory) ||
        !GetTempFileNameA(directory, "x86", 0, path)) {
        return 2;
    }

    HANDLE file = CreateFileA(path, GENERIC_READ | GENERIC_WRITE, 0, NULL,
                              CREATE_ALWAYS,
                              FILE_ATTRIBUTE_TEMPORARY | FILE_FLAG_DELETE_ON_CLOSE,
                              NULL);
    if (file == INVALID_HANDLE_VALUE) {
        DeleteFileA(path);
        return 3;
    }

    DWORD transferred = 0;
    if (!WriteFile(file, replacement_code, sizeof(replacement_code),
                   &transferred, NULL) ||
        transferred != sizeof(replacement_code) ||
        SetFilePointer(file, 0, NULL, FILE_BEGIN) == INVALID_SET_FILE_POINTER) {
        CloseHandle(file);
        return 4;
    }

    unsigned char *code = VirtualAlloc(NULL, 4096, MEM_COMMIT | MEM_RESERVE,
                                       PAGE_EXECUTE_READWRITE);
    if (!code) {
        CloseHandle(file);
        return 5;
    }
    CopyMemory(code, initial_code, sizeof(initial_code));
    FlushInstructionCache(GetCurrentProcess(), code, sizeof(initial_code));

    generated_fn run = (generated_fn)code;
    int before = run();
    transferred = 0;
    BOOL read_ok = ReadFile(file, code, sizeof(replacement_code), &transferred, NULL);
    int after = read_ok && transferred == sizeof(replacement_code) ? run() : -1;

    printf("read-file-smc before=%x after=%x read=%lu error=%lu\n",
           before, after, (unsigned long)transferred,
           (unsigned long)GetLastError());
    VirtualFree(code, 0, MEM_RELEASE);
    CloseHandle(file);
    return before == 0x11 && after == 0x22 ? 63 : 6;
}
