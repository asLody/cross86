#include <stdint.h>
#include <stdio.h>
#include <windows.h>

extern int module_inline_smc(void);

int main(void) {
    uintptr_t page = (uintptr_t)module_inline_smc & ~(uintptr_t)4095;
    DWORD old_protection = 0;
    if (!VirtualProtect((void *)page, 4096, PAGE_EXECUTE_READWRITE, &old_protection)) {
        return 2;
    }

    int value = module_inline_smc();
    printf("module-smc value=%x\n", value);
    return value == 0x22 ? 46 : 3;
}
