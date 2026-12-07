/* Raster anchors and directional causal refinement on native signed int16. */
#include <stdint.h>

#define API __declspec(dllexport)

static int clamp(int value, int lo, int hi) {
    return value < lo ? lo : (value > hi ? hi : value);
}

static int mean(int a, int b) {
    return (a + b + 1) >> 1;
}

static int anchor(const int16_t *plane, const int16_t *previous,
                  int i, int row_stride, int col_stride,
                  int has_north, int has_west, int weight) {
    int north = has_north ? plane[i - row_stride] : 0;
    int west = has_west ? plane[i - col_stride] : north;
    int nw = has_north && has_west ? plane[i - row_stride - col_stride] : west;
    if (!has_north) north = west;
    int lo = north < west ? north : west;
    int hi = north < west ? west : north;
    int center = clamp(north + west - nw, lo, hi);
    if (!previous) return center;
    if (!has_north && !has_west) return previous[i];

    int dz_n = has_north ? north - previous[i - row_stride] : west - previous[i - col_stride];
    int dz_w = has_west ? west - previous[i - col_stride] : dz_n;
    int z = clamp(previous[i] + mean(dz_n, dz_w), -32768, 32767);
    return (center * (4 - weight) + z * weight + 2) >> 2;
}

static int interpolate(const int16_t *plane, int i, int stride, int has_high) {
    int low = plane[i - stride];
    return has_high ? mean(low, plane[i + stride]) : low;
}

static int predicted(const int16_t *p, const int16_t *prev, int r, int c,
                     int height, int width, int stage, int weight) {
    int i = r * width + c;
    if (stage == 0 || stage == 3) {
        int step = stage == 0 ? 2 : 1;
        return anchor(p, prev, i, step * width, step, r > 0, c > 0, weight);
    }

    int rows = stage == 1;
    int stride = rows ? width : 1;
    int high = rows ? r + 1 < height : c + 1 < width;
    int center = interpolate(p, i, stride, high);
    int causal = 0, count = 0;
    /* Read the preceding pixel along the refinement line and the preceding slice. */
    if (rows ? r > 1 : c > 1) {
        int back = i - 2 * stride;
        causal += p[back] - interpolate(p, back, stride, 1);
        ++count;
    }
    if (rows ? c >= 2 : r >= 1) {
        int back = i - (rows ? 2 : width);
        causal += p[back] - interpolate(p, back, stride, high);
        ++count;
    }
    if (prev) {
        causal += prev[i] - interpolate(prev, i, stride, high);
        ++count;
    }
    int correction = count ? causal * weight / (4 * count) : 0;
    return clamp(center + correction, -32768, 32767);
}

static int16_t signed_word(int x) {
    unsigned word = (unsigned)x & 65535;
    return (int16_t)(word < 32768 ? (int)word : (int)word - 65536);
}

API int process_stage(int16_t *volume, const uint8_t *mask, int depth, int height,
                      int width, int stage, int weight, int decode,
                      int32_t *residuals, int length) {
    int index = 0;
    int first_row = stage == 1, first_col = stage == 2;
    int row_step = stage < 2 ? 2 : 1;
    int col_step = stage == 3 ? 1 : 2;
    int pitch = height * width;
    for (int z = 0; z < depth; ++z) {
        int16_t *plane = volume + z * pitch;
        const int16_t *previous = z ? plane - pitch : 0;
        for (int r = first_row; r < height; r += row_step) {
            for (int c = first_col; c < width; c += col_step) {
                int i = r * width + c;
                if (!mask[z * pitch + i]) continue;
                if (index == length) return -1;
                int center = predicted(plane, previous, r, c, height, width, stage, weight);
                if (decode) plane[i] = signed_word(center + residuals[index]);
                else residuals[index] = signed_word(plane[i] - center);
                ++index;
            }
        }
    }
    return index == length ? 0 : -2;
}
