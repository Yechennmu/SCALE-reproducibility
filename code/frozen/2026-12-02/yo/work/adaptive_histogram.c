/* E2: adaptive conditional histogram over signed residuals with a 16-bit escape. */
#define HIST_SYMBOLS 128
#define HIST_CONTEXTS 8
#define ESCAPE 127

typedef struct {
    unsigned short freq[HIST_SYMBOLS];
    unsigned short tree[HIST_SYMBOLS + 1];
    unsigned int total;
} Histogram;
typedef struct { Histogram hist[HIST_CONTEXTS]; } Discrete;

static void hist_add(Histogram *h, int index, int amount) {
    h->freq[index] += amount;
    h->total += amount;
    for (int j = index + 1; j <= HIST_SYMBOLS; j += j & -j) h->tree[j] += amount;
}
static void hist_reset(Histogram *h, int rescale) {
    h->total = 0;
    for (int j=0; j<=HIST_SYMBOLS; ++j) h->tree[j]=0;
    for (int j=0; j<HIST_SYMBOLS; ++j) {
        int n = rescale ? (h->freq[j]+1)/2 : 1;
        h->freq[j]=0;
        hist_add(h, j, n);
    }
}
API void *hist_new(void) {
    Discrete *d=calloc(1,sizeof(Discrete));
    if(d) for(int i=0; i<HIST_CONTEXTS; ++i) hist_reset(&d->hist[i],0);
    return d;
}
static unsigned hist_low(const Histogram *h, int index) {
    unsigned sum=0;
    for(int j=index; j>0; j-= j & -j) sum+=h->tree[j];
    return sum;
}
static int hist_find(const Histogram *h, unsigned count, unsigned *lower) {
    int current=0;
    unsigned sum=0;
    for(int bit=HIST_SYMBOLS; bit>0; bit>>=1) {
        int candidate=current+bit;
        if(candidate<=HIST_SYMBOLS && sum+h->tree[candidate]<=count) {
            sum+=h->tree[candidate];
            current=candidate;
        }
    }
    *lower=sum;
    return current;
}
static void symbol_update(Range *r, unsigned unit, unsigned lower, unsigned frequency) {
    if(r->decode) r->code -= unit*lower;
    else r->low += unit*lower;
    r->range = unit*frequency;
    while(r->range < (1u<<24)) {
        r->range <<= 8;
        if(r->decode) r->code=(r->code<<8)|get(r);
        else shift_low(r);
    }
}
API int histogram_frame(Discrete *state, uint8_t *data, int capacity, int decode, int n,
                        int32_t *delta, const uint8_t *k, const uint8_t *detail) {
    Range r={0};
    r.range=UINT32_MAX; r.pending=1; r.data=data; r.cap=capacity; r.decode=decode;
    if(decode) for(int j=0;j<5;++j) r.code=(r.code<<8)|get(&r);
    for(int i=0;i<n&&!r.error;++i) {
        if(k[i]>10 || delta[i]<INT16_MIN || delta[i]>INT16_MAX) return -2;
        int scale = k[i]<2 ? 0 : k[i]<4 ? 1 : k[i]<6 ? 2 : 3;
        Histogram *h=&state->hist[2*scale+(detail[i]>=2)];
        unsigned unit=r.range/h->total, lower;
        int value = delta[i];
        unsigned zigzag = value<0 ? -2*value-1 : 2*value;
        int symbol = zigzag<ESCAPE ? zigzag : ESCAPE;
        if(decode) {
            unsigned target=r.code/unit;
            if(target>=h->total) return -3;
            symbol=hist_find(h,target,&lower);
        } else {
            lower=hist_low(h,symbol);
        }
        symbol_update(&r,unit,lower,h->freq[symbol]);
        if(symbol==ESCAPE) {
            unsigned fixed=r.range>>16;
            if(decode) { zigzag=r.code/fixed; if(zigzag>UINT16_MAX) return -4; }
            symbol_update(&r,fixed,zigzag,1);
        } else zigzag=symbol;
        if(decode) delta[i]=(zigzag&1) ? -(int)(zigzag/2)-1 : (int)(zigzag/2);
        if(h->total>=4096) hist_reset(h,1);
        hist_add(h,symbol,1);
    }
    if(!decode) for(int j=0;j<5;++j) shift_low(&r);
    if(r.error || (decode && r.pos!=capacity)) return -1;
    return r.pos;
}

