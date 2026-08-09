#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <windows.h>

typedef int (*generated_fn)(void);

static int run_child(HANDLE address_pipe, HANDLE resume_event) {
    unsigned char *code = VirtualAlloc(NULL, 4096, MEM_COMMIT | MEM_RESERVE,
                                      PAGE_EXECUTE_READWRITE);
    if (!code) {
        return 2;
    }

    const unsigned char body[] = {
        0xb8, 0x11, 0x00, 0x00, 0x00, /* mov eax, 0x11 */
        0xc3,                         /* ret */
    };
    memcpy(code, body, sizeof(body));
    FlushInstructionCache(GetCurrentProcess(), code, sizeof(body));

    generated_fn run = (generated_fn)code;
    if (run() != 0x11) {
        return 3;
    }

    uintptr_t address = (uintptr_t)code;
    DWORD written = 0;
    if (!WriteFile(address_pipe, &address, sizeof(address), &written, NULL) ||
        written != sizeof(address)) {
        return 4;
    }
    CloseHandle(address_pipe);

    if (WaitForSingleObject(resume_event, 5000) != WAIT_OBJECT_0) {
        return 5;
    }
    CloseHandle(resume_event);

    int result = run();
    VirtualFree(code, 0, MEM_RELEASE);
    return result == 0x22 ? 54 : 6;
}

static int run_parent(const char *self) {
    SECURITY_ATTRIBUTES inherit = {
        .nLength = sizeof(inherit),
        .lpSecurityDescriptor = NULL,
        .bInheritHandle = TRUE,
    };
    HANDLE read_pipe = NULL;
    HANDLE write_pipe = NULL;
    if (!CreatePipe(&read_pipe, &write_pipe, &inherit, 0) ||
        !SetHandleInformation(read_pipe, HANDLE_FLAG_INHERIT, 0)) {
        return 7;
    }
    HANDLE resume_event = CreateEventA(&inherit, TRUE, FALSE, NULL);
    if (!resume_event) {
        return 8;
    }

    char command[2048];
    int length = snprintf(command, sizeof(command), "\"%s\" child %llu %llu",
                          self, (unsigned long long)(uintptr_t)write_pipe,
                          (unsigned long long)(uintptr_t)resume_event);
    if (length <= 0 || (size_t)length >= sizeof(command)) {
        return 9;
    }

    STARTUPINFOA startup = {.cb = sizeof(startup)};
    PROCESS_INFORMATION process = {0};
    if (!CreateProcessA(self, command, NULL, NULL, TRUE, 0, NULL, NULL,
                        &startup, &process)) {
        return 10;
    }
    CloseHandle(write_pipe);

    uintptr_t address = 0;
    DWORD read = 0;
    if (!ReadFile(read_pipe, &address, sizeof(address), &read, NULL) ||
        read != sizeof(address)) {
        TerminateProcess(process.hProcess, 11);
        return 11;
    }
    CloseHandle(read_pipe);

    const unsigned char replacement = 0x22;
    SIZE_T written = 0;
    if (!WriteProcessMemory(process.hProcess, (void *)(address + 1),
                            &replacement, sizeof(replacement), &written) ||
        written != sizeof(replacement) ||
        !FlushInstructionCache(process.hProcess, (void *)address, 6)) {
        TerminateProcess(process.hProcess, 12);
        return 12;
    }
    SetEvent(resume_event);
    CloseHandle(resume_event);

    if (WaitForSingleObject(process.hProcess, 5000) != WAIT_OBJECT_0) {
        TerminateProcess(process.hProcess, 13);
        return 13;
    }
    DWORD status = 0;
    if (!GetExitCodeProcess(process.hProcess, &status)) {
        status = 14;
    }
    CloseHandle(process.hThread);
    CloseHandle(process.hProcess);
    return (int)status;
}

int main(int argc, char **argv) {
    if (argc == 4 && strcmp(argv[1], "child") == 0) {
        return run_child((HANDLE)(uintptr_t)_strtoui64(argv[2], NULL, 10),
                         (HANDLE)(uintptr_t)_strtoui64(argv[3], NULL, 10));
    }

    char self[MAX_PATH];
    DWORD length = GetModuleFileNameA(NULL, self, sizeof(self));
    if (!length || length >= sizeof(self)) {
        return 15;
    }
    return run_parent(self);
}
