#include <stdint.h>

extern int adx_multiply_checked(uint64_t output[7], const uint64_t input[6],
                                uint64_t factor);
extern uint64_t pext_subtract(uint64_t output[6], const uint64_t lhs[6],
                              const uint64_t rhs[6], uint64_t mask);

static uint64_t next(uint64_t *state) {
    *state ^= *state << 13;
    *state ^= *state >> 7;
    *state ^= *state << 17;
    return *state;
}

static uint64_t pext(uint64_t value, uint64_t mask) {
    uint64_t output = 0;
    uint64_t bit = 1;
    while (mask != 0) {
        uint64_t lowest = mask & (0 - mask);
        if (value & lowest) {
            output |= bit;
        }
        mask &= mask - 1;
        bit <<= 1;
    }
    return output;
}

int main(void) {
    uint64_t state = UINT64_C(0x9e3779b97f4a7c15);
    for (unsigned round = 0; round < 4096; ++round) {
        uint64_t input[6];
        uint64_t output[7] = {0};
        uint64_t expected[7] = {0};
        for (unsigned index = 0; index < 6; ++index) {
            input[index] = next(&state);
        }
        uint64_t factor = next(&state);
        unsigned __int128 carry = 0;
        for (unsigned index = 0; index < 6; ++index) {
            unsigned __int128 product =
                (unsigned __int128)input[index] * factor + carry;
            expected[index] = (uint64_t)product;
            carry = product >> 64;
        }
        expected[6] = (uint64_t)carry;

        if (adx_multiply_checked(output, input, factor) != 0) {
            return 1;
        }
        for (unsigned index = 0; index < 7; ++index) {
            if (output[index] != expected[index]) {
                return 2;
            }
        }


        uint64_t rhs[6];
        uint64_t difference[6] = {0};
        uint64_t expected_difference[6] = {0};
        for (unsigned index = 0; index < 6; ++index) {
            rhs[index] = next(&state);
        }
        uint64_t mask = next(&state);
        uint64_t borrow = 0;
        for (unsigned index = 0; index < 6; ++index) {
            unsigned __int128 subtrahend =
                (unsigned __int128)pext(rhs[index], mask) + borrow;
            uint64_t low = (uint64_t)subtrahend;
            expected_difference[index] = input[index] - low;
            borrow = input[index] < low || (subtrahend >> 64) != 0;
        }
        uint64_t returned = pext_subtract(difference, input, rhs, mask);
        if (returned != (uint64_t)(0 - borrow)) {
            return 3;
        }
        for (unsigned index = 0; index < 6; ++index) {
            if (difference[index] != expected_difference[index]) {
                return 4;
            }
        }
    }
    return 71;
}
