/* Causal prediction and byte-rANS decoding for a 128x128 anchor slice. */
#include <stdint.h>
#include <stdlib.h>
#include <stddef.h>
#define API __declspec(dllexport)
#define NF 28
#define UNIT (1u << 23)

static int clip(int x, int lo, int hi) { return x<lo?lo:(x>hi?hi:x); }
static int at(const uint8_t *p,int w,int r,int c) { return p[r*w+clip(c,0,w-1)]; }
static int mean(int a,int b) { return (a+b+1)/2; }
static int median3(int a,int b,int c) { return clip(c,a<b?a:b,a>b?a:b); }

/* The current row only contributes strictly earlier columns. For r=0
   replicate the last known pixel instead of sampling an unreconstructed row. */
static int features(const uint8_t *img, const uint8_t *prev, int have_z,
                    int r,int c,int w,int16_t *x,int *activity,int *category) {
    int n=r?at(img,w,r-1,c):0;
    int l=c?img[r*w+c-1]:n;
    if (!r) n=l;
    int ll=c>1?img[r*w+c-2]:l, lll=c>2?img[r*w+c-3]:ll;
    int nw=r?at(img,w,r-1,c-1):l, ne=r?at(img,w,r-1,c+1):l;
    int nww=r?at(img,w,r-1,c-2):l, nee=r?at(img,w,r-1,c+2):l;
    int nn=r>1?at(img,w,r-2,c):n, nnw=r>1?at(img,w,r-2,c-1):nw;
    int nne=r>1?at(img,w,r-2,c+1):ne, nnww=r>1?at(img,w,r-2,c-2):nww;
    int nnee=r>1?at(img,w,r-2,c+2):nee, nnn=r>2?at(img,w,r-3,c):nn;
    int med=median3(l,n,l+n-nw);
    int gh=abs(n-nw)+abs(ne-n)+abs(l-ll)+abs(nn-nnw);
    int gv=abs(l-nw)+abs(n-nn)+abs(ne-nne)+abs(nw-nnw);
    int gist=(gh+gv+4)/8;
    *activity=gist;
    *category=(((med>7)+(med>31)+(med>100))*3+(gist>4)+(gist>15))*3+(gh>gv/2)+(gh>2*gv);
    int z=have_z?at(prev,w,r,c):med;
    int zl=have_z?at(prev,w,r,c-1):z;
    int zn=(have_z&&r)?at(prev,w,r-1,c):z;
    int blend=((gh+2)*n+(gv+2)*l)/(gh+gv+4);
    int raw[NF]={med+1,l,n,nw,ne,ll,nn,nww,nee,nnw,nne,nnww,nnee,lll,nnn,
                 clip(2*n-nn,0,255),clip(2*l-ll,0,255),clip(2*ne-nnee,0,255),
                 clip(2*nw-nnww,0,255),blend,median3(l,n,ne),
                 z,clip(z+l-zl,0,255),clip(z+n-zn,0,255),
                 median3(n,ne,n+ne-nne),median3(nw,n,l+n-nw),
                 clip(n+mean(l-nw,ne-nne),0,255),mean(n,ne)};
    for(int k=0;k<NF;k++) x[k]=(int16_t)(raw[k]-med);
    return med;
}

static int scale_key(int center,int gradient,const int *errors,int r,int c,int w) {
    int a=c?abs(errors[r*w+c-1]):0;
    int b=r?abs(errors[(r-1)*w+c]):0;
    int d=r?abs(errors[(r-1)*w+clip(c-1,0,w-1)]):0;
    int e=r?abs(errors[(r-1)*w+clip(c+1,0,w-1)]):0;
    int sum=a+b+d+e;
    int intensity=(center>3)+(center>9)+(center>24)+(center>55)+(center>110)+(center>200);
    int rough=(gradient>2)+(gradient>5)+(gradient>10)+(gradient>20)+(gradient>45);
    int past=(sum>5)+(sum>13)+(sum>29)+(sum>61)+(sum>125);
    return (intensity*6+rough)*6+past;
}

API void extract(const uint8_t *x,const uint8_t *prev,int have_z,int h,int w,
                 int16_t *design,uint8_t *med,uint8_t *group) {
    for(int r=0;r<h;r++) for(int c=0;c<w;c++) {
        int i=r*w+c,g,act;
        med[i]=(uint8_t)features(x,prev,have_z,r,c,w,design+i*NF,&act,&g);
        group[i]=(uint8_t)g;
    }
}

/* Operation 0 replays the known image to collect centers and scale keys.
   Operation 1 initializes every pixel by decoding the stream in raster order. */
API int raster(int decode,uint8_t *img,const uint8_t *prev,int have_z,int h,int w,
       const int16_t *coef,const uint8_t *mask,uint8_t *centers,uint16_t *keys,
       const uint8_t *scale,const uint16_t *cdf,const uint8_t *data,int size) {
    uint32_t state=0;
    if(decode){
        if(size<4) return -1;
        for(int j=0;j<4;j++) state|=(uint32_t)data[j]<<(8*j);
        if(state<UNIT) return -1;
    }
    int *errors=calloc((size_t)h*w,sizeof(int));
    if(!errors) return -2;
    int pos=4,status=0;
    for(int r=0;r<h;r++) for(int c=0;c<w;c++){
        int i=r*w+c,g,act,delta=0;
        int16_t x[NF];
        int center=features(img,prev,have_z,r,c,w,x,&act,&g);
        for(int k=0;k<NF;k++) delta+=(int)x[k]*coef[g*NF+k];
        center=clip(center+((delta+128)>>8),0,255);
        int key=scale_key(center,act,errors,r,c,w);
        if(!decode){centers[i]=(uint8_t)center; keys[i]=(uint16_t)key;}
        else if(mask[i]){
            const uint16_t *p=cdf+((size_t)scale[key]*256+center)*256;
            unsigned v=state&32767;
            int lo=0,hi=255;
            while(hi-lo>1){int mid=(hi+lo)/2;if(p[mid]<=v)lo=mid;else hi=mid;}
            img[i]=(uint8_t)(lo+1);
            state=(p[lo+1]-p[lo])*(state>>15)+v-p[lo];
            while(state<UNIT){if(pos==size){status=-3;goto end;} state=(state<<8)|data[pos++];}
        } else img[i]=0;
        errors[i]=(int)img[i]-center;
    }
    if(decode && (pos!=size || state!=UNIT)) status=-4;
end:
    free(errors);
    return status;
}
