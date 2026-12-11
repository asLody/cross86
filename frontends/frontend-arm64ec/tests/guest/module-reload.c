#include <stdint.h>
#include <string.h>
#include <windows.h>

typedef int (*module_value_fn)(void);

static int sibling_path(char *path, const char *name) {
    DWORD length = GetModuleFileNameA(NULL, path, MAX_PATH);
    if (!length || length >= MAX_PATH) {
        return 0;
    }
    char *separator = strrchr(path, '\\');
    if (!separator) {
        return 0;
    }
    separator++;
    size_t remaining = MAX_PATH - (size_t)(separator - path);
    return strlen(name) + 1 <= remaining && strcpy_s(separator, remaining, name) == 0;
}

static int load_value(const char *path, HMODULE *module, module_value_fn *function) {
    *module = LoadLibraryA(path);
    if (!*module) {
        return 0;
    }
    *function = (module_value_fn)GetProcAddress(*module, "module_value");
    return *function != NULL;
}

int main(void) {
    char first_path[MAX_PATH];
    char second_path[MAX_PATH];
    if (!sibling_path(first_path, "reload-a.dll") ||
        !sibling_path(second_path, "reload-b.dll")) {
        return 2;
    }

    HMODULE first = NULL;
    module_value_fn first_value = NULL;
    if (!load_value(first_path, &first, &first_value) || first_value() != 0x11) {
        return 3;
    }
    uintptr_t first_base = (uintptr_t)first;
    if (!FreeLibrary(first)) {
        return 4;
    }

    HMODULE second = NULL;
    module_value_fn second_value = NULL;
    if (!load_value(second_path, &second, &second_value)) {
        return 5;
    }
    uintptr_t second_base = (uintptr_t)second;
    int value = second_value();
    FreeLibrary(second);
    if (first_base != second_base) {
        return 6;
    }
    if (value != 0x22) {
        return 7;
    }
    return 58;
}
