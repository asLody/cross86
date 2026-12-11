#include <stdint.h>
#include <string.h>
#include <windows.h>

typedef int (*generated_fn)(void);

static void write_code(void *address, uint32_t value) {
    unsigned char code[] = {0xb8, 0, 0, 0, 0, 0xc3};
    memcpy(code + 1, &value, sizeof(value));
    memcpy(address, code, sizeof(code));
}

static int run_code(void *address) {
    return ((generated_fn)address)();
}

static int test_virtual_remap(void) {
    void *first = VirtualAlloc(NULL, 4096, MEM_RESERVE | MEM_COMMIT,
                               PAGE_EXECUTE_READWRITE);
    if (!first) {
        return 0;
    }
    write_code(first, 0x11);
    if (run_code(first) != 0x11 || !VirtualFree(first, 0, MEM_RELEASE)) {
        return 0;
    }

    void *second = VirtualAlloc(first, 4096, MEM_RESERVE | MEM_COMMIT,
                                PAGE_EXECUTE_READWRITE);
    if (second != first) {
        if (second) {
            VirtualFree(second, 0, MEM_RELEASE);
        }
        return 0;
    }
    write_code(second, 0x22);
    int ok = run_code(second) == 0x22;
    VirtualFree(second, 0, MEM_RELEASE);
    return ok;
}

static int test_section_remap(void) {
    HANDLE first_section = CreateFileMappingW(INVALID_HANDLE_VALUE, NULL,
                                               PAGE_EXECUTE_READWRITE, 0, 4096, NULL);
    if (!first_section) {
        return 0;
    }
    void *first = MapViewOfFile(first_section,
                                FILE_MAP_READ | FILE_MAP_WRITE | FILE_MAP_EXECUTE,
                                0, 0, 4096);
    if (!first) {
        CloseHandle(first_section);
        return 0;
    }
    write_code(first, 0x33);
    if (run_code(first) != 0x33 || !UnmapViewOfFile(first)) {
        CloseHandle(first_section);
        return 0;
    }
    CloseHandle(first_section);

    HANDLE second_section = CreateFileMappingW(INVALID_HANDLE_VALUE, NULL,
                                                PAGE_EXECUTE_READWRITE, 0, 4096, NULL);
    if (!second_section) {
        return 0;
    }
    void *second = MapViewOfFileEx(second_section,
                                  FILE_MAP_READ | FILE_MAP_WRITE | FILE_MAP_EXECUTE,
                                  0, 0, 4096, first);
    if (second != first) {
        if (second) {
            UnmapViewOfFile(second);
        }
        CloseHandle(second_section);
        return 0;
    }
    write_code(second, 0x44);
    int ok = run_code(second) == 0x44;
    UnmapViewOfFile(second);
    CloseHandle(second_section);
    return ok;
}

static DWORD WINAPI protect_worker(void *parameter) {
    uintptr_t seed = (uintptr_t)parameter;
    unsigned char *code = VirtualAlloc(NULL, 4096, MEM_RESERVE | MEM_COMMIT,
                                       PAGE_EXECUTE_READWRITE);
    if (!code) {
        return 1;
    }
    write_code(code, (uint32_t)seed);
    for (uint32_t i = 0; i != 128; ++i) {
        DWORD old_protection;
        if (!VirtualProtect(code, 4096, PAGE_READWRITE, &old_protection)) {
            return 2;
        }
        uint32_t expected = (uint32_t)seed + i;
        write_code(code, expected);
        if (!VirtualProtect(code, 4096, PAGE_EXECUTE_READ, &old_protection)) {
            return 3;
        }
        if (run_code(code) != (int)expected) {
            return 4;
        }
    }
    VirtualFree(code, 0, MEM_RELEASE);
    return 0;
}

static int test_concurrent_protect(void) {
    HANDLE threads[2] = {
        CreateThread(NULL, 0, protect_worker, (void *)(uintptr_t)0x1000, 0, NULL),
        CreateThread(NULL, 0, protect_worker, (void *)(uintptr_t)0x2000, 0, NULL),
    };
    if (!threads[0] || !threads[1]) {
        return 0;
    }
    if (WaitForMultipleObjects(2, threads, TRUE, 30000) != WAIT_OBJECT_0) {
        return 0;
    }
    DWORD first = 1;
    DWORD second = 1;
    GetExitCodeThread(threads[0], &first);
    GetExitCodeThread(threads[1], &second);
    CloseHandle(threads[0]);
    CloseHandle(threads[1]);
    return first == 0 && second == 0;
}

int main(void) {
    if (!test_virtual_remap()) {
        return 2;
    }
    if (!test_section_remap()) {
        return 3;
    }
    if (!test_concurrent_protect()) {
        return 4;
    }
    return 68;
}
