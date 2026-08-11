#include <stdint.h>

extern uint64_t imul16_flags(uint16_t lhs, uint16_t rhs, uint32_t seed);
extern uint64_t imul32_flags(uint32_t lhs, uint32_t rhs, uint32_t seed);
extern uint64_t imul64_flags(uint64_t lhs, uint64_t rhs, uint32_t seed);

enum {
    FLAG_CF = 1u << 0,
    FLAG_PF = 1u << 2,
    FLAG_OF = 1u << 11,
};

static unsigned parity(uint8_t value) {
    value ^= value >> 4;
    value &= 0xf;
    return (0x9669u >> value) & 1u;
}

static int check_flags(uint64_t flags, uint64_t low, unsigned overflow) {
    unsigned expected = parity((uint8_t)low) ? FLAG_PF : 0;
    if (overflow) {
        expected |= FLAG_CF | FLAG_OF;
    }
    return (flags & (FLAG_CF | FLAG_PF | FLAG_OF)) == expected;
}

int main(void) {
    static const int64_t values[][2] = {
        {0, 0},
        {1, 1},
        {-1, 2},
        {0x7fff, 2},
        {-0x8000, 1},
        {0x1234, 0x1357},
    };

    for (unsigned seed = 0; seed != 2; ++seed) {
        for (unsigned index = 0; index != sizeof(values) / sizeof(values[0]); ++index) {
            int64_t lhs = values[index][0];
            int64_t rhs = values[index][1];

            int32_t product16 = (int16_t)lhs * (int16_t)rhs;
            if (!check_flags(imul16_flags((uint16_t)lhs, (uint16_t)rhs, seed),
                             (uint16_t)product16,
                             product16 != (int16_t)product16)) {
                return 1;
            }

            int64_t product32 = (int32_t)lhs * (int64_t)(int32_t)rhs;
            if (!check_flags(imul32_flags((uint32_t)lhs, (uint32_t)rhs, seed),
                             (uint32_t)product32,
                             product32 != (int32_t)product32)) {
                return 2;
            }

            __int128 product64 = (__int128)lhs * (__int128)rhs;
            if (!check_flags(imul64_flags((uint64_t)lhs, (uint64_t)rhs, seed),
                             (uint64_t)product64,
                             product64 != (int64_t)product64)) {
                return 3;
            }
        }
    }

    return 75;
}
