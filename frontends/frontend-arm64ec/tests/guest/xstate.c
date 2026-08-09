#include <stdio.h>
#include <windows.h>
#include <xmmintrin.h>

extern void direct_xsave64(void *area, unsigned int mask);
extern void direct_xrstor64(void *area, unsigned int mask);
extern void direct_fxsave64(void *area);
extern void direct_fxrstor64(void *area);

int main(void) {
    _Alignas(64) unsigned char xsave_area[1024] = {0};
    _Alignas(16) unsigned char fxsave_area[512] = {0};
    unsigned int original = _mm_getcsr();
    unsigned int changed = original ^ 0x2000;

    direct_xsave64(xsave_area, 3);
    _mm_setcsr(changed);
    direct_xrstor64(xsave_area, 3);
    unsigned int after_xrstor = _mm_getcsr();

    direct_fxsave64(fxsave_area);
    _mm_setcsr(changed);
    direct_fxrstor64(fxsave_area);
    unsigned int after_fxrstor = _mm_getcsr();

    printf("xstate original=%x xrstor=%x fxrstor=%x\n",
           original, after_xrstor, after_fxrstor);
    return after_xrstor == original && after_fxrstor == original ? 48 : 3;
}
