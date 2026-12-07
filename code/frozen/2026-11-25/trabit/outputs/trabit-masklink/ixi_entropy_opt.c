/* Binary range coder and causal intensity-rank model for native IXI int16. */
#include <stdint.h>
#include <stdlib.h>
#include <limits.h>

#define API __declspec(dllexport)
#define EVENTS 160
#define K_MAX 10
#define BASES 11
#define LEVEL2 8
#define LEVEL3 16
#define PROB 4096u

typedef struct { uint16_t zero, total; } Count;
typedef struct {
    Count global[EVENTS];
    Count scale[BASES][EVENTS];
    Count near[BASES][LEVEL2][EVENTS];
    Count detail[BASES][LEVEL2][LEVEL3][EVENTS];
} Model;
API void *model_new(void) { return calloc(1, sizeof(Model)); }
API void model_free(void *m) { free(m); }
API int model_bytes(void) { return (int)sizeof(Model); }

typedef struct {
    uint32_t range, code;
    uint64_t low;
    uint8_t cache, *data;
    int pending, pos, cap, error, decode;
} Range;
static void put(Range *r, int x) {
    if (r->pos >= r->cap) { r->error = 1; return; }
    r->data[r->pos++] = (uint8_t)x;
}
static unsigned get(Range *r) {
    if (r->pos >= r->cap) { r->error = 1; return 0; }
    return r->data[r->pos++];
}
static void shift_low(Range *r) {
    uint32_t lo = (uint32_t)r->low;
    unsigned carry = (unsigned)(r->low >> 32);
    if (lo < 0xff000000 || carry) {
        unsigned c = r->cache;
        do { put(r, c + carry); c = 255; } while (--r->pending);
        r->cache = (uint8_t)(lo >> 24);
    }
    ++r->pending;
    r->low = (uint32_t)(lo << 8);
}
static void update(Count *c, int bit) {
    if (c->total >= 511) { c->zero = (c->zero + 1) >> 1; c->total = (c->total + 1) >> 1; }
    c->zero += !bit;
    ++c->total;
}
static unsigned blend(Count *c, unsigned prior, unsigned strength) {
    return (c->zero * PROB + strength * prior) / (c->total + strength);
}
typedef struct { Count *a, *b, *c, *d; } Context;
static int event(Range *r, Context *ctx, int eid, int value) {
    Count *a=ctx->a+eid, *b=ctx->b+eid, *c=ctx->c+eid, *d=ctx->d+eid;
    unsigned prob = blend(d, blend(c, blend(b, blend(a, PROB/2, 2), 12), 20), 32);
    if (prob < 1) prob=1;
    if (prob >= PROB) prob=PROB-1;
    uint32_t boundary = (r->range >> 12) * prob;
    if (r->decode) value = r->code >= boundary;
    if (value) {
        r->range -= boundary;
        if (r->decode) r->code -= boundary; else r->low += boundary;
    } else r->range = boundary;
    while (r->range < (1u << 24)) {
        r->range <<= 8;
        if (r->decode) r->code = (r->code << 8) | get(r); else shift_low(r);
    }
    update(a, value); update(b, value); update(c, value); update(d, value);
    return value;
}
static int log2_floor(unsigned v) {
    int i=0; while (v >>= 1) ++i; return i;
}
static int nearest_rank(int y, int center) {
    if (y >= 2*center-1) return y-1;
    if (y < center) return 2*(center-y)-1;
    return 2*(y-center);
}
static int rank_value(int rank, int center) {
    if (rank >= 2*center-2) return rank+1;
    return (rank & 1) ? center - (rank+1)/2 : center+rank/2;
}
/* pred, k and features are reconstructed before the first bit of each frame.
   A fresh range interval frames each packet. Counts persist within a modality. */
API int frame(Model *m, uint8_t *data, int capacity, int decode, int n,
              int32_t *residual, const int32_t *pred, const uint8_t *k,
              const uint8_t *features) {
    Range r={0};
    r.range=UINT32_MAX; r.pending=1; r.data=data; r.cap=capacity; r.decode=decode;
    if (decode) for (int j=0; j<5; ++j) r.code = (r.code<<8)|get(&r);
    int activity=32;
    for (int i=0; i<n && !r.error; ++i) {
        int s=k[i], p=pred[i], y=decode ? 0 : p + residual[i];
        if (s>K_MAX || (!decode && (y<INT16_MIN || y>INT16_MAX))) return -2;
        unsigned abs_p=(unsigned)abs(p);
        int mag=abs_p==0 ? 0 : log2_floor(1+abs_p) - s + 2;
        if (mag<0) mag=0;
        if (mag>7) mag=7;
        int detail=2*features[i]+(activity>=32);
        if (detail>=LEVEL3) return -3;
        Context ctx={m->global,m->scale[s],m->near[s][mag],m->detail[s][mag][detail]};
        if (event(&r,&ctx,0,y==0)) y=0;
        else {
            int neg=event(&r,&ctx,1,y<0);
            int center=neg ? -p : p;
            if (center<1) center=1;
            if (center>32768) center=32768;
            int word=decode ? 1 : nearest_rank(abs(y),center)+1;
            int exponent=log2_floor(word), prefix=1;
            for (int b=3; b>=0; --b)
                prefix=(prefix<<1)|event(&r,&ctx,1+prefix,(exponent>>b)&1);
            exponent=prefix-16;
            int restored=1, high_prefix=0;
            for (int b=exponent-1; b>=0; --b) {
                int depth=exponent-1-b;
                /* Higher mantissa bits retain local shape. Low bit is the
                   residual direction whenever the centered rank is in range. */
                int eid = b==0 ? 24+(exponent<8?exponent:8) :
                          depth==0 ? 36+exponent :
                          depth==1 ? 52+2*exponent+high_prefix :
                          84+(b<12?b:12);
                int bit=event(&r,&ctx,eid,(word>>b)&1);
                if (depth==0) high_prefix=bit;
                restored=(restored<<1)|bit;
            }
            int value=rank_value(restored-1,center);
            y=neg ? -value : value;
            if (y<INT16_MIN || y>INT16_MAX) return -4;
        }
        int e=y-p;
        if (decode) residual[i]=e;
        int norm=(16*abs(e)) >> s;
        activity=(3*activity+(norm<128?norm:128)+2)>>2;
    }
    if (!decode) for (int j=0; j<5; ++j) shift_low(&r);
    if (r.error || (decode && r.pos != capacity)) return -1;
    return r.pos;
}

