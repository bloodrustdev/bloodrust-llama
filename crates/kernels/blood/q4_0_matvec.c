// Reference Blood C-ABI hot kernel (oracle: scalar Q4_0 matvec). Replace with Blood-compiled
// kernels where they win on real hardware.

#include <stddef.h>
#include <stdint.h>

typedef struct block_q4_0 {
    uint16_t d;
    uint8_t qs[16];
} block_q4_0;

static float f16_to_f32(uint16_t h) {
    uint32_t sign = ((uint32_t)(h & 0x8000u)) << 16;
    uint32_t exp = (h & 0x7C00u) >> 10;
    uint32_t mant = (h & 0x03FFu);
    uint32_t f;
    if (exp == 0) {
        if (mant == 0) {
            f = sign;
            float out;
            __builtin_memcpy(&out, &f, sizeof(out));
            return out;
        }
        exp = 1;
        while ((mant & 0x0400u) == 0) {
            mant <<= 1;
            exp--;
        }
        mant &= 0x03FFu;
    } else if (exp == 31) {
        f = sign | 0x7F800000u | (mant << 13);
        float out;
        __builtin_memcpy(&out, &f, sizeof(out));
        return out;
    }
    exp = exp + (127u - 15u);
    f = sign | (exp << 23) | (mant << 13);
    float out;
    __builtin_memcpy(&out, &f, sizeof(out));
    return out;
}

static float dot_q4_0_row(const block_q4_0 *b, const float *x) {
    float d = f16_to_f32(b->d);
    float acc = 0.0f;
    for (int j = 0; j < 16; ++j) {
        uint8_t q = b->qs[j];
        float v0 = (float)((q & 0x0f) - 8);
        float v1 = (float)((q >> 4) - 8);
        acc += v0 * x[j] + v1 * x[j + 16];
    }
    return acc * d;
}

int bloodrust_q4_0_matvec(
    size_t nrows,
    size_t ncols,
    const void *weight_blocks,
    const float *x,
    float *y) {
    (void)ncols;
    const size_t blocks_per_row = ncols / 32;
    const block_q4_0 *rows = (const block_q4_0 *)weight_blocks;
    for (size_t r = 0; r < nrows; ++r) {
        float acc = 0.0f;
        const block_q4_0 *row = rows + r * blocks_per_row;
        for (size_t bi = 0; bi < blocks_per_row; ++bi) {
            acc += dot_q4_0_row(&row[bi], x + bi * 32);
        }
        y[r] = acc;
    }
    return 0;
}