#include <stdint.h>
#include <string.h>
#include <windows.h>

typedef int (*generated_fn)(void);
typedef int (*toggle_fn)(uint32_t iterations);

static int test_backward_retranslation(void) {
    unsigned char *code = VirtualAlloc(NULL, 4096, MEM_COMMIT | MEM_RESERVE,
                                      PAGE_EXECUTE_READWRITE);
    if (!code) {
        return 0;
    }

    const unsigned char body[] = {
        0xb8, 0x11, 0x00, 0x00, 0x00,       /* mov eax, 0x11 */
        0x85, 0xc9,                         /* test ecx, ecx */
        0x74, 0x0b,                         /* jz done */
        0x80, 0x35, 0xf1, 0xff, 0xff, 0xff, /* xor byte [rip-15], 0x33 */
        0x33,
        0xff, 0xc9,                         /* dec ecx */
        0xeb, 0xec,                         /* jmp start */
        0xc3,                               /* done: ret */
    };
    memcpy(code, body, sizeof(body));
    FlushInstructionCache(GetCurrentProcess(), code, sizeof(body));

    toggle_fn run = (toggle_fn)code;
    int initial = run(0);
    int odd = run(31);
    int even = run(32);
    int odd_again = run(1);
    VirtualFree(code, 0, MEM_RELEASE);
    return initial == 0x11 && odd == 0x22 && even == 0x22 &&
           odd_again == 0x11;
}

static int test_cross_page_instruction(void) {
    enum { PAGE_SIZE = 4096, ALLOCATION_SIZE = PAGE_SIZE * 2 };
    unsigned char *pages =
        VirtualAlloc(NULL, ALLOCATION_SIZE, MEM_COMMIT | MEM_RESERVE,
                     PAGE_EXECUTE_READWRITE);
    if (!pages) {
        return 0;
    }

    unsigned char *code = pages + PAGE_SIZE - 3;
    const unsigned char body[] = {
        0xb8, 0x78, 0x56, 0x34, 0x12, /* mov eax, 0x12345678 */
        0xc3,                         /* ret */
    };
    memcpy(code, body, sizeof(body));
    FlushInstructionCache(GetCurrentProcess(), code, sizeof(body));

    generated_fn run = (generated_fn)code;
    int before = run();
    const uint32_t replacement = 0x6badf00d;
    memcpy(code + 1, &replacement, sizeof(replacement));
    FlushInstructionCache(GetCurrentProcess(), code, sizeof(body));
    int after = run();

    VirtualFree(pages, 0, MEM_RELEASE);
    return before == 0x12345678 && after == 0x6badf00d;
}

int main(void) {
    if (!test_backward_retranslation()) {
        return 2;
    }
    if (!test_cross_page_instruction()) {
        return 3;
    }
    return 61;
}
