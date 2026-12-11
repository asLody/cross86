#include <stdlib.h>
#include <windows.h>

static volatile LONG callback_count;
static volatile LONG callback_failed;

static int __cdecl compare_ints(const void *left, const void *right) {
    if (GetCurrentThreadId() == 0) {
        callback_failed = 1;
    }
    InterlockedIncrement(&callback_count);
    int a = *(const int *)left;
    int b = *(const int *)right;
    return (a > b) - (a < b);
}

int main(void) {
    int values[] = {
        31, 7,  19, 2,  29, 11, 23, 5,  17, 13, 3,  37, 41, 1,  43, 47,
        59, 53, 61, 67, 73, 71, 79, 83, 97, 89, 101, 103, 107, 109, 113, 127,
    };
    const size_t count = sizeof(values) / sizeof(values[0]);
    qsort(values, count, sizeof(values[0]), compare_ints);

    if (callback_failed || callback_count == 0) {
        return 2;
    }
    for (size_t index = 1; index < count; ++index) {
        if (values[index - 1] > values[index]) {
            return 3;
        }
    }
    return 55;
}
