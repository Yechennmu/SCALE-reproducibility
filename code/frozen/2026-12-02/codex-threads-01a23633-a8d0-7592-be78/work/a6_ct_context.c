/* Context-conditioned residual symbols for the existing A6 causal traversal. */
#include <stdint.h>
#include <string.h>

#define API __declspec(dllexport)
#define UNIT (1u << 23)
#define PREC 15
#define ALPHABET 64

static int magnitude(int value) { return value < 0 ? -value : value; }

static int context(int center, int scale, int detail, int recent, int mode) {
    int intensity = (center > -1040) + (center > -950) + (center > -700)
                  + (center > -300) + (center > -100) + (center > 100);
    int activity = (recent > 9) + (recent > 19) + (recent > 40)
                 + (recent > 85) + (recent > 185) + (recent > 420);
    int roughness = (detail >= 2) + (detail >= 4);
    if (mode == 0) return scale * 7 + activity;
    if (mode == 1) return (intensity * 11 + scale) * 7 + activity;
    return ((intensity * 11 + scale) * 3 + roughness) * 7 + activity;
}

static int token(int value, int *shift) {
    int t = value;
    *shift = 0;
    while (t >= 8) { t >>= 1; ++*shift; }
    return t + 4 * *shift;
}

API void collect_context(const int16_t *deltas, const int32_t *centers, const uint8_t *scale,
                         const uint8_t *detail, int length, int mode, uint16_t *contexts) {
    int recent = 0;
    for (int i = 0; i < length; i++) {
        contexts[i] = (uint16_t)context(centers[i], scale[i], detail[i], recent, mode);
        recent += magnitude(deltas[i]);
        if (i >= 3) recent -= magnitude(deltas[i-3]);
    }
}

static int emit(uint32_t *state, uint32_t first, uint32_t frequency, int precision,
                uint8_t *output, int *at) {
    uint32_t limit = ((UNIT >> precision) << 8) * frequency;
    while (*state >= limit) {
        if (*at <= 4) return 0;
        output[--*at] = (uint8_t)*state;
        *state >>= 8;
    }
    *state = (*state / frequency << precision) + (*state % frequency) + first;
    return 1;
}

static int refill(uint32_t *state, const uint8_t *data, int size, int *at) {
    while (*state < UNIT) {
        if (*at >= size) return 0;
        *state = (*state << 8) | data[(*at)++];
    }
    return 1;
}

API int pack_context(const int16_t *deltas, const uint16_t *contexts, int length,
                     const uint16_t *cdf, uint8_t *output, int capacity) {
    uint32_t state = UNIT;
    int at = capacity;
    for (int i = length-1; i >= 0; --i) {
        int delta = deltas[i];
        int value = delta < 0 ? -2 * delta - 1 : 2 * delta;
        int shift;
        int symbol = token(value, &shift);
        if (shift && !emit(&state, value & ((1 << shift)-1), 1, shift, output, &at)) return -1;
        const uint16_t *row = cdf + contexts[i] * (ALPHABET+1);
        if (!emit(&state, row[symbol], row[symbol+1] - row[symbol], PREC, output, &at)) return -2;
    }
    if (at < 4) return -3;
    at -= 4;
    memcpy(output+at, &state, 4);
    return at;
}

API int unpack_context(const int32_t *centers, const uint8_t *scale, const uint8_t *detail,
                       int length, int mode, const uint16_t *cdf, const uint8_t *data,
                       int size, int32_t *result) {
    uint32_t state;
    if (size < 4) return -1;
    memcpy(&state, data, 4);
    if (state < UNIT) return -1;
    int recent = 0, at = 4;
    for (int i = 0; i < length; i++) {
        int id = context(centers[i], scale[i], detail[i], recent, mode);
        const uint16_t *row = cdf + id * (ALPHABET+1);
        int value = state & ((1 << PREC)-1), low = 0, high = ALPHABET;
        while (high-low > 1) {
            int middle = (low+high)/2;
            if (row[middle] <= value) low = middle;
            else high = middle;
        }
        state = (row[low+1]-row[low]) * (state >> PREC) + value-row[low];
        if (low > 59 || !refill(&state, data, size, &at)) return -2;
        int shift = low < 8 ? 0 : low/4-1;
        int code = (low-4*shift) << shift;
        if (shift) {
            code += state & ((1 << shift)-1);
            state >>= shift;
            if (!refill(&state, data, size, &at)) return -3;
        }
        int delta = (code & 1) ? -(code+1)/2 : code/2;
        result[i] = delta;
        recent += magnitude(delta);
        if (i >= 3) recent -= magnitude(result[i-3]);
    }
    return (at == size && state == UNIT) ? 0 : -4;
}
