#include <stdint.h>
#include <string.h>
#include <windows.h>

static volatile LONG ready;
static volatile LONG stop;
static volatile LONG failed;
static _Alignas(32) uint8_t src_buf[256];
static _Alignas(32) uint8_t dst_buf[256];

static DWORD WINAPI worker(void *unused) {
    (void)unused;
    for (int i = 0; i < 256; ++i) {
        src_buf[i] = (uint8_t)(0x11 + i * 7);
    }
    ready = 1;
    while (!stop) {
        __asm__ volatile(
            "vmovdqu   0(%[s]), %%ymm0\n\t"
            "vmovdqu  32(%[s]), %%ymm1\n\t"
            "vmovdqu  64(%[s]), %%ymm2\n\t"
            "vmovdqu  96(%[s]), %%ymm3\n\t"
            "vmovdqu 128(%[s]), %%ymm4\n\t"
            "vmovdqu 160(%[s]), %%ymm5\n\t"
            "vmovdqu 192(%[s]), %%ymm6\n\t"
            "vmovdqu 224(%[s]), %%ymm7\n\t"
            "xor %%ecx, %%ecx\n\t"
            "1:\n\t"
            "vmovdqu %%ymm0,   0(%[d])\n\t"
            "vmovdqu %%ymm1,  32(%[d])\n\t"
            "vmovdqu %%ymm2,  64(%[d])\n\t"
            "vmovdqu %%ymm3,  96(%[d])\n\t"
            "vmovdqu %%ymm4, 128(%[d])\n\t"
            "vmovdqu %%ymm5, 160(%[d])\n\t"
            "vmovdqu %%ymm6, 192(%[d])\n\t"
            "vmovdqu %%ymm7, 224(%[d])\n\t"
            "inc %%ecx\n\t"
            "cmp $64, %%ecx\n\t"
            "jb 1b\n\t"
            "xor %%ecx, %%ecx\n\t"
            "2:\n\t"
            "vmovdqu   0(%[s]), %%ymm8\n\t"
            "vmovdqu  32(%[s]), %%ymm9\n\t"
            "vmovdqu %%ymm8,   0(%[d])\n\t"
            "vmovdqu %%ymm9,  32(%[d])\n\t"
            "inc %%ecx\n\t"
            "cmp $64, %%ecx\n\t"
            "jb 2b\n\t"
            "vzeroupper\n\t"
            :
            : [s] "r"(src_buf), [d] "r"(dst_buf)
            : "rcx", "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7",
              "ymm8", "ymm9", "cc", "memory");
        if (memcmp(src_buf, dst_buf, 256) != 0) {
            failed = 1;
            return 1;
        }
    }
    return 0;
}

int main(void) {
    HANDLE thread = CreateThread(NULL, 0, worker, NULL, 0, NULL);
    if (!thread) {
        return 2;
    }
    while (!ready) {
        SwitchToThread();
    }
    for (int i = 0; i < 200 && !failed; ++i) {
        Sleep(1);
        if (SuspendThread(thread) == (DWORD)-1) {
            return 3;
        }
        CONTEXT context = {0};
        context.ContextFlags = CONTEXT_CONTROL | CONTEXT_INTEGER;
        if (!GetThreadContext(thread, &context)) {
            ResumeThread(thread);
            return 4;
        }
        if (ResumeThread(thread) == (DWORD)-1) {
            return 5;
        }
    }
    stop = 1;
    if (WaitForSingleObject(thread, 5000) != WAIT_OBJECT_0) {
        return 6;
    }
    CloseHandle(thread);
    return failed ? 7 : 96;
}
