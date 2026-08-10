#include <stdint.h>
#include <windows.h>

extern int x64_component(void);
int call_dispatch(void *dispatch, void *target);

int main(void) {
    HMODULE translator = GetModuleHandleW(L"xtajit64se.dll");
    if (!translator) {
        translator = GetModuleHandleW(L"cross86jit64se.dll");
    }
    if (!translator) {
        translator = GetModuleHandleW(L"libarm64ecfex.dll");
    }
    if (!translator) {
        return 2;
    }
    void *dispatch = (void *)GetProcAddress(translator, "DispatchJump");
    if (!dispatch) {
        return 3;
    }
    uintptr_t alias = (uintptr_t)&x64_component + (UINT64_C(1) << 30);
    return call_dispatch(dispatch, (void *)alias) == 0x1234 ? 74 : 4;
}
