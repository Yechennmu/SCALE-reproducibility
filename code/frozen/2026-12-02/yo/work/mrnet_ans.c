/* Byte rANS for the conditional 8-bit distribution of nonzero MRNet voxels. */
#include <stdint.h>
#include <stddef.h>
#define API __declspec(dllexport)
#define LOWER (1u << 23)
#define TOTAL (1u << 15)

API int pack_symbols(int n, const uint16_t *low, const uint16_t *freq,
                     uint8_t *buffer, int capacity) {
    uint32_t state = LOWER;
    int pos = capacity;
    for (int i = n-1; i >= 0; --i) {
        uint32_t f = freq[i];
        if (!f || low[i] + f > TOTAL) return -1;
        while (state >= ((LOWER >> 15) << 8) * f) {
            if (!pos) return -1;
            buffer[--pos] = (uint8_t)state;
            state >>= 8;
        }
        state = ((state / f) << 15) + state % f + low[i];
    }
    for (int j=0; j<4; ++j) {
        if (!pos) return -1;
        buffer[--pos] = (uint8_t)(state >> (24 - 8*j));
    }
    return pos;
}

API int unpack_frame(const uint8_t *data, int size, int n,
                     const int32_t *p, const int64_t *dot, const int16_t *coef,
                     int width, const int32_t *group, const int32_t *neighbor,
                     const uint8_t *scale, const uint16_t *cdf, int32_t *y) {
    if (size < 4) return -1;
    uint32_t state = 0;
    for (int j=0; j<4; ++j) state |= (uint32_t)data[j] << (8*j);
    if (state < LOWER) return -1;
    int pos = 4;
    for (int i=0; i<n; ++i) {
        int64_t acc = dot[i];
        const int16_t *w = coef + (size_t)group[i]*width + width-12;
        for (int j=0; j<12; ++j) {
            int k = neighbor[12*i+j];
            if (k >= i) return -2;
            if (k >= 0) acc += (int64_t)w[j] * (y[k] - p[i]);
        }
        int center = p[i] + (int)((acc+64)>>7);
        if (center < 0) center = 0;
        if (center > 255) center = 255;
        const uint16_t *row = cdf + ((size_t)scale[i]*256 + center)*256;
        unsigned target = state & (TOTAL-1);
        int lo = 0, hi = 255;
        while (hi-lo > 1) {
            int mid = (lo+hi)/2;
            if (row[mid] <= target) lo=mid; else hi=mid;
        }
        state = (row[lo+1]-row[lo])*(state>>15) + target-row[lo];
        y[i] = lo+1;
        while (state < LOWER) {
            if (pos >= size) return -3;
            state = (state<<8) | data[pos++];
        }
    }
    return (state == LOWER && pos == size) ? 0 : -4;
}
