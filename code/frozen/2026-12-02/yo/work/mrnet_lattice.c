/* rANS decoding of one dense refinement plane. The previous plane's
   prediction errors and the fixed predictor are already known on entry. */
#include <stdint.h>
#define API __declspec(dllexport)
#define LOWER (1u << 23)

API int refine(const uint8_t *data, int size, int h, int w, const uint8_t *mask,
               const int32_t *base, const uint8_t *group, const int16_t *coef,
               const int32_t *previous, const int16_t *scale_offset,
               const uint16_t *cdf, uint8_t *out) {
    if (size < 4) return -1;
    uint32_t state=0;
    for (int j=0;j<4;j++) state |= (uint32_t)data[j] << (8*j);
    if (state < LOWER) return -1;
    int pos=4;
    const int dy[6]={0,-1,-1,-1,0,-2}, dx[6]={-1,0,-1,1,-2,0};
    for (int r=0;r<h;r++) for(int c=0;c<w;c++) {
        int i=r*w+c;
        if(!mask[i]) {out[i]=0; continue;}
        const int16_t *row=coef+8*group[i];
        int correction=row[0]+row[7]*previous[i], activity=0;
        for(int j=0;j<6;j++) {
            int y=r+dy[j], x=c+dx[j], err=0;
            if(y>=0 && x>=0 && x<w) {int k=y*w+x; err=out[k]-base[k];}
            correction+=row[j+1]*err;
            if(j<4) activity+=err<0?-err:err;
        }
        int center=base[i]+((correction+128)>>8);
        if(center<0) center=0; if(center>255) center=255;
        int band=(activity>5)+(activity>13)+(activity>29)+(activity>69);
        int s=scale_offset[5*i+band];
        if(s<0 || s>35) return -2;
        const uint16_t *prob=cdf+((size_t)s*256+center)*256;
        int low=0, high=255;
        unsigned v=state&32767;
        while(high-low>1) { int mid=(low+high)/2; if(prob[mid]<=v) low=mid; else high=mid; }
        out[i]=(uint8_t)(low+1);
        state=(prob[low+1]-prob[low])*(state>>15)+v-prob[low];
        while(state<LOWER) {
            if(pos==size) return -3;
            state=(state<<8)|data[pos++];
        }
    }
    return pos==size && state==LOWER ? 0 : -4;
}
