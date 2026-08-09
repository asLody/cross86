#include <stdio.h>
#include <stdlib.h>
#include <windows.h>

extern LONG direct_nt_query_system_time(unsigned int syscall_id, LARGE_INTEGER *time);

int main(int argc, char **argv) {
    LARGE_INTEGER time = {0};
    char *end = NULL;

    if (argc != 2) {
        return 2;
    }

    unsigned long syscall_id = strtoul(argv[1], &end, 0);
    if (*argv[1] == '\0' || *end != '\0' || syscall_id > UINT_MAX) {
        return 3;
    }

    LONG status = direct_nt_query_system_time((unsigned int)syscall_id, &time);
    printf("syscall status=%08lx time=%lld\n", status, time.QuadPart);
    return status >= 0 && time.QuadPart != 0 ? 43 : 4;
}
