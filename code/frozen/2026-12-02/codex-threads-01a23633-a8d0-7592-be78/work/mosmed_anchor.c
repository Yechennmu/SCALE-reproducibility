/* Signed-16 raster anchor prediction. Coefficients are fixed-point Q8. */
#include <stdint.h>
#include <stdlib.h>

#define API __declspec(dllexport)
#define FEATURES 28

static int clip(int x, int lo, int hi) {
    return x < lo ? lo : (x > hi ? hi : x);
}

static int voxel(const int16_t *plane, int width, int row, int column) {
    return plane[row * width + clip(column, 0, width - 1)];
}

static int clamp_between(int value, int a, int b) {
    return clip(value, a < b ? a : b, a > b ? a : b);
}

static int mean_up(int a, int b) {
    const int sum = a + b;
    return sum / 2 + (sum % 2 > 0);
}

static int describe(const int16_t *image, const int16_t *previous,
                    int row, int column, int width, int32_t *design, int *group) {
    int n = row ? voxel(image, width, row - 1, column) : -2048;
    int l = column ? voxel(image, width, row, column - 1) : n;
    if (!row) n = l;
    int ll = column > 1 ? voxel(image, width, row, column - 2) : l;
    int lll = column > 2 ? voxel(image, width, row, column - 3) : ll;
    int nw = row ? voxel(image, width, row - 1, column - 1) : l;
    int ne = row ? voxel(image, width, row - 1, column + 1) : l;
    int nww = row ? voxel(image, width, row - 1, column - 2) : l;
    int nee = row ? voxel(image, width, row - 1, column + 2) : l;
    int nn = row > 1 ? voxel(image, width, row - 2, column) : n;
    int nnw = row > 1 ? voxel(image, width, row - 2, column - 1) : nw;
    int nne = row > 1 ? voxel(image, width, row - 2, column + 1) : ne;
    int nnww = row > 1 ? voxel(image, width, row - 2, column - 2) : nww;
    int nnee = row > 1 ? voxel(image, width, row - 2, column + 2) : nee;
    int nnn = row > 2 ? voxel(image, width, row - 3, column) : nn;
    int med = clamp_between(l + n - nw, l, n);
    int gh = abs(n - nw) + abs(ne - n) + abs(l - ll) + abs(nn - nnw);
    int gv = abs(l - nw) + abs(n - nn) + abs(ne - nne) + abs(nw - nnw);
    int activity = (gh + gv + 4) / 8;
    int intensity_group = (med > -950) + (med > -300) + (med > 150);
    int gradient_group = (activity > 4) + (activity > 15);
    int direction_group = (gh > gv / 2) + (gh > 2 * gv);
    *group = (intensity_group * 3 + gradient_group) * 3 + direction_group;
    int z = previous ? voxel(previous, width, row, column) : med;
    int zl = previous ? voxel(previous, width, row, column - 1) : z;
    int zn = previous && row ? voxel(previous, width, row - 1, column) : z;
    int blend = (int)(((int64_t)(gh + 2) * n + (int64_t)(gv + 2) * l) / (gh + gv + 4));
    int raw[FEATURES] = {
        med + 1, l, n, nw, ne, ll, nn, nww, nee, nnw, nne, nnww, nnee, lll, nnn,
        clip(2*n - nn, -32768, 32767), clip(2*l - ll, -32768, 32767),
        clip(2*ne - nnee, -32768, 32767), clip(2*nw - nnww, -32768, 32767),
        blend, clamp_between(ne, l, n), z,
        clip(z + l - zl, -32768, 32767), clip(z + n - zn, -32768, 32767),
        clamp_between(n + ne - nne, n, ne), clamp_between(l + n - nw, nw, n),
        clip(n + mean_up(l - nw, ne - nne), -32768, 32767), mean_up(n, ne)
    };
    for (int k = 0; k < FEATURES; k++) design[k] = raw[k] - med;
    return med;
}

API void extract(const int16_t *image, const int16_t *previous, int height, int width,
                 int32_t *design, int32_t *base, uint8_t *groups) {
    for (int row = 0; row < height; row++) {
        for (int column = 0; column < width; column++) {
            int i = row * width + column;
            int group;
            base[i] = describe(image, previous, row, column, width,
                               design + i * FEATURES, &group);
            groups[i] = (uint8_t)group;
        }
    }
}

API void raster(int decode, int16_t *image, const int16_t *previous, int height, int width,
                const int16_t *coefficients, const uint8_t *support, uint16_t *residuals) {
    size_t index = 0;
    for (int row = 0; row < height; row++) {
        for (int column = 0; column < width; column++) {
            int i = row * width + column;
            if (!support[i]) {
                if (decode) image[i] = -2048;
                continue;
            }
            int group;
            int32_t design[FEATURES];
            int center = describe(image, previous, row, column, width, design, &group);
            int64_t delta = 0;
            for (int k = 0; k < FEATURES; k++) {
                delta += (int64_t)design[k] * coefficients[group * FEATURES + k];
            }
            int64_t biased = delta + 128;
            int correction = (int)(biased / 256 - (biased % 256 < 0));
            center = clip(center + correction, -32768, 32767);
            if (decode) {
                int value = ((int)residuals[index] + center) & 65535;
                image[i] = (int16_t)(value > 32767 ? value - 65536 : value);
            } else {
                residuals[index] = (uint16_t)((int)image[i] - center);
            }
            index++;
        }
    }
}
