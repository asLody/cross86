#include <stdint.h>
#include <windows.h>

extern int x64_component(void);
int call_dispatch(void *dispatch, void *target);

static volatile LONG callback_result;

static void CALLBACK threadpool_callback(
    PTP_CALLBACK_INSTANCE instance,
    void *context,
    PTP_WORK work
) {
    (void)instance;
    (void)context;
    (void)work;
    InterlockedExchange(&callback_result, 0x5678);
}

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
    if (call_dispatch(dispatch, (void *)alias) != 0x1234) {
        return 4;
    }
    uintptr_t region = alias & ~(uintptr_t)0xffff;
    unsigned char *mapping = VirtualAlloc((void *)region, 0x10000,
                                          MEM_RESERVE | MEM_COMMIT,
                                          PAGE_EXECUTE_READWRITE);
    if (mapping == NULL) {
        mapping = VirtualAlloc((void *)region, 0x10000, MEM_COMMIT,
                               PAGE_EXECUTE_READWRITE);
    }
    if (mapping != (void *)region) {
        return 7;
    }
    unsigned char *body = (unsigned char *)alias;
    body[0] = 0xb8;
    body[1] = 0x21;
    body[2] = 0x43;
    body[3] = 0x00;
    body[4] = 0x00;
    body[5] = 0xc3;
    FlushInstructionCache(GetCurrentProcess(), body, 6);
    if (call_dispatch(dispatch, body) != 0x4321) {
        return 8;
    }

    PTP_WORK work = CreateThreadpoolWork(threadpool_callback, NULL, NULL);
    if (!work) {
        return 5;
    }
    SubmitThreadpoolWork(work);
    WaitForThreadpoolWorkCallbacks(work, FALSE);
    CloseThreadpoolWork(work);
    return callback_result == 0x5678 ? 74 : 6;
}
