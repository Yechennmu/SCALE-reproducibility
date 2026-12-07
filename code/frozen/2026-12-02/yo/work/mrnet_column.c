/* Column completion from previously decoded interpolation errors. */
#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>

#define WIDTH 26
#define LOWER (1u << 23)

static int bound(int x, int lo, int hi) {
    return x < lo ? lo : (x > hi ? hi : x);
}

static const int dy[] = {0,-1,-1,-1,0,-2,-1,-1,-2,-2,-3,0,-2,-2,-4,-1};
static const int dx[] = {-1,0,-1,1,-2,0,-2,2,-1,1,0,-3,-2,2,0,3};

/* obs contains only a decoded prefix in decode mode. Neither this function
   nor the correction may inspect the current sample or a later sample. */
static int predictors(int r,int c,int h,int w,const uint8_t *known,
        const uint8_t *obs,const int32_t *base,const int32_t *prev_error,
        const int16_t *old,const int16_t *innovation,const int16_t *prev_innovation,
        int16_t *x,int *activity) {
    int i=r*w+c;
    int left=known[i],right=known[r*w+bound(c+1,0,w-1)];
    int slope=right-left;
    int delta=old[0]+old[7]*prev_error[i];
    int distance_sum=0,weighted=0,weights=0,best_cost=100000,best_innov=0;
    int edge_sum=0,edge_weight=0;
    int error[16]={0},innov[16]={0},edge[2]={0};
    for(int k=0;k<16;k++){
        int rr=r+dy[k],cc=c+dx[k];
        if(rr<0 || rr>=h || cc<0 || cc>=w) continue;
        int j=rr*w+cc;
        error[k]=(int)obs[j]-base[j];
        innov[k]=innovation[j];
        if(k<6) delta+=old[k+1]*error[k];
        if(k<4) distance_sum+=abs(error[k]);
        int l=known[j],v=known[rr*w+bound(cc+1,0,w-1)];
        int cost=abs(l-left)+abs(v-right)+2*(abs(dx[k])+abs(dy[k]));
        int weight=512/(4+cost);
        weighted+=weight*innov[k];weights+=weight;
        if(cost<best_cost){best_cost=cost;best_innov=innov[k];}
        int gradient=v-l;
        int detail=(int)obs[j]-(l+v+1)/2;
        int transported=bound(detail*slope*gradient/(gradient*gradient+64),-96,96);
        if(k<2) edge[k]=transported;
        edge_sum+=weight*transported;edge_weight+=weight;
    }
    int center=bound(base[i]+((delta+128)>>8),0,255);
    *activity=(distance_sum>5)+(distance_sum>13)+(distance_sum>29)+(distance_sum>69);
    x[0]=1;
    for(int k=0;k<6;k++) x[1+k]=(int16_t)innov[k];
    for(int k=6;k<16;k++) x[k+1]=(int16_t)error[k];
    x[17]=prev_innovation[i];
    x[18]=(int16_t)(weights?weighted/weights:0);
    x[19]=(int16_t)best_innov;
    x[20]=(int16_t)bound(2*innov[1]-innov[5],-64,64);
    x[21]=(int16_t)bound(2*innov[0]-innov[4],-64,64);
    x[22]=(int16_t)edge[0]; x[23]=(int16_t)edge[1];
    x[24]=(int16_t)(edge_weight?edge_sum/edge_weight:0);
    x[25]=(int16_t)bound((left+right+1)/2-center,-96,96);
    return center;
}

/* inspect=0 collects features, 1 replays a fit, 2 decodes a real rANS packet. */
__declspec(dllexport) int scan(int op,int h,int w,const uint8_t *known,uint8_t *obs,
        const int32_t *base,const uint8_t *group,const int16_t *old_coef,
        const int32_t *prev_error,const int16_t *prev_innov,int16_t *innov,
        const int16_t *new_coef,int16_t *features,uint8_t *centers,uint8_t *bands,
        const uint8_t *mask,const int16_t *scales,const uint16_t *cdf,const uint8_t *data,int size) {
    uint32_t state=0; int pos=4;
    if(op==2){
        if(size<4) return -1;
        for(int j=0;j<4;j++) state|=(uint32_t)data[j]<<(8*j);
        if(state<LOWER) return -1;
    }
    for(int r=0;r<h;r++) for(int c=0;c<w;c++){
        int i=r*w+c,g=group[i],band;
        int16_t x[WIDTH];
        int original=predictors(r,c,h,w,known,obs,base,prev_error,old_coef+8*g,innov,prev_innov,x,&band);
        int p=original;
        if(op!=0){
            int correction=0;
            for(int j=0;j<WIDTH;j++) correction+=x[j]*new_coef[g*WIDTH+j];
            p=bound(original+((correction+128)>>8),0,255);
        }
        if(op!=2){
            if(op==0) memcpy(features+i*WIDTH,x,sizeof(x));
            centers[i]=(uint8_t)p;
            bands[i]=(uint8_t)band;
        }else if(!mask[i]){
            obs[i]=0;
        }else{
            int s=scales[i*5+band];
            if(s<0 || s>35) return -2;
            const uint16_t *row=cdf+((size_t)s*256+p)*256;
            unsigned v=state&32767;
            int lo=0,hi=255;
            while(hi-lo>1){int mid=(lo+hi)/2;if(row[mid]<=v)lo=mid;else hi=mid;}
            obs[i]=(uint8_t)(lo+1);
            state=(row[lo+1]-row[lo])*(state>>15)+v-row[lo];
            while(state<LOWER){if(pos==size) return -3;state=(state<<8)|data[pos++];}
        }
        innov[i]=(int)obs[i]-original;
    }
    return op==2 && (pos!=size || state!=LOWER) ? -4 : 0;
}
