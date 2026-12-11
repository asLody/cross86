#include <stdint.h>
#include <stdlib.h>
#include <windows.h>

extern int abi_callback_run(void *base, size_t count, size_t width,
                            int(__cdecl *compare)(const void *, const void *));

static volatile LONG callbacks;

static int __cdecl compare_ints(const void *left, const void *right) {
    InterlockedIncrement(&callbacks);
    int a = *(const int *)left;
    int b = *(const int *)right;
    return (a > b) - (a < b);
}

int main(void) {
    int values[] = {31, 7, 19, 2, 29, 11, 23, 5, 17, 13, 3, 37};
    const size_t count = sizeof(values) / sizeof(values[0]);
    if (!abi_callback_run(values, count, sizeof(values[0]), compare_ints)) {
        return 2;
    }
    if (callbacks == 0) {
        return 3;
    }
    for (size_t index = 1; index < count; ++index) {
        if (values[index - 1] > values[index]) {
            return 4;
        }
    }
    return 76;
}
