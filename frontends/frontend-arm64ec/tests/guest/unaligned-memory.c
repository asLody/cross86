#include <stdint.h>
#include <string.h>

extern uint64_t unaligned_load64(const uint8_t *address);
extern void unaligned_store64(uint8_t *address, uint64_t value);

int main(void) {
    _Alignas(16) uint8_t bytes[24] = {0};
    const uint64_t initial = UINT64_C(0x8877665544332211);
    uint64_t stored = 0;

    memcpy(bytes + 1, &initial, sizeof(initial));
    for (uint64_t index = 0; index != 64; ++index) {
        if (unaligned_load64(bytes) != initial + index) {
            return 2;
        }
        unaligned_store64(bytes, initial + index + 1);
    }
    memcpy(&stored, bytes + 1, sizeof(stored));
    return stored == initial + 64 ? 80 : 3;
}
