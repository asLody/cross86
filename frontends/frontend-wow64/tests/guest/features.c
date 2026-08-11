#include <immintrin.h>
#include <stdint.h>

__attribute__((noinline, target("avx2,fma,bmi,bmi2")))
static int run_extended_isa(void)
{
    uint32_t words[8];
    __m256i vector = _mm256_set1_epi32(0x12345678);
    _mm256_storeu_si256((__m256i *)words, vector);
    for (unsigned int index = 0; index < 8; ++index) {
        if (words[index] != 0x12345678)
            return 1;
    }

    if (_andn_u32(0x00ff00ff, 0x12345678) != 0x12005600)
        return 2;
    if (_pext_u32(0x12345678, 0x0f0f0f0f) != 0x00002468)
        return 3;

    __m128 product = _mm_fmadd_ss(
        _mm_set_ss(2.0f), _mm_set_ss(3.0f), _mm_set_ss(4.0f));
    if (_mm_cvtss_f32(product) != 10.0f)
        return 4;
    return 0;
}

int main(void)
{
    int result = run_extended_isa();
    return result ? 80 + result : 75;
}
