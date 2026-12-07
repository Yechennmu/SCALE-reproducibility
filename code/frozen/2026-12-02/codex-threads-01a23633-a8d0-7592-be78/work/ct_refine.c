/* Signed CT refinement with known lattice points, causal predecessors and byte rANS. */
#include "mosmed_anchor.c"
#include <string.h>
#define DIMS 47
#define CLASSES (36*3)
#define CONTEXTS (8*32)
#define SYMBOLS 64
#define UNIT (1u<<23)
#define PREC 15
#define BACKGROUND_VALUE (-2048)

static int point(const int16_t *p,int h,int w,int r,int c){
    return p[clip(r,0,h-1)*w + clip(c,0,w-1)];
}
static int even_point(const int16_t *p,int h,int w,int r,int c){
    return p[clip(r,0,(h-1)&~1)*w+clip(c,0,(w-1)&~1)];
}
static int design_at(const int16_t *p,const int16_t *z,int h,int w,int r,int c,int32_t *x,int *group,int *contrast){
    int base=describe(p,z,r,c,w,x,group);
    int r0=r&~1,c0=c&~1,r1=(r+1)&~1,c1=(c+1)&~1;
    int a=even_point(p,h,w,r0,c0), b=even_point(p,h,w,r0,c1);
    int d=even_point(p,h,w,r1,c0), e=even_point(p,h,w,r1,c1);
    int avg=(a+b+d+e)/4;
    int ly=c?point(p,h,w,r,c-1):(r?point(p,h,w,r-1,c):BACKGROUND_VALUE);
    int n=r?point(p,h,w,r-1,c):ly;
    int lo=a,hi=a;
    int lattice[4]={a,b,d,e};
    for(int i=1;i<4;i++){if(lattice[i]<lo)lo=lattice[i];if(lattice[i]>hi)hi=lattice[i];}
    *contrast=hi-lo;
    int phase=(r&1)?((c&1)?2:1):0;
    *group=(*group)*3+phase;
    int left=even_point(p,h,w,r0,c0-2), right=even_point(p,h,w,r0,c1+2);
    int top=even_point(p,h,w,r0-2,c0), bottom=even_point(p,h,w,r1+2,c0);
    int zavg=z?(even_point(z,h,w,r0,c0)+even_point(z,h,w,r0,c1)+
                even_point(z,h,w,r1,c0)+even_point(z,h,w,r1,c1))/4:avg;
    int raw[DIMS-FEATURES]={a,b,d,e,avg,left,right,top,bottom,
        clip(avg+(avg-left)/4,-32768,32767),clip(avg+(avg-top)/4,-32768,32767),
        clamp_between(base,lo,hi),clamp_between(ly,lo,hi),clamp_between(n,lo,hi),
        z?clip(avg+point(z,h,w,r,c)-zavg,-32768,32767):avg,
        even_point(p,h,w,r1,c0-2),even_point(p,h,w,r0-2,c1),even_point(p,h,w,r1,c1+2),
        even_point(p,h,w,r1+2,c1)};
    for(int j=FEATURES;j<DIMS;j++)x[j]=raw[j-FEATURES]-base;
    return base;
}
API void samples(const int16_t *p,const int16_t *z,int h,int w,const int32_t *at,int count,
                 int32_t *design,int32_t *targets,uint8_t *groups){
    for(int j=0;j<count;j++){
        int g,contrast,i=at[j];
        int b=design_at(p,z,h,w,i/w,i%w,design+(size_t)j*DIMS,&g,&contrast);
        targets[j]=p[i]-b; groups[j]=(uint8_t)g;
    }
}
static int bucket(int value){
    if(value<=1)return 0;
    unsigned bits=0,v=(unsigned)value;
    while(v>>=1)bits++;
    int sub=(value>>(bits-1))&1;
    return clip((int)bits*2+sub,0,31);
}
static int ctx_for(int center,int energy){
    int group=(center>-1040)+(center>-950)+(center>-750)+(center>-350)+(center>-110)+(center>0)+(center>120);
    return group*32+bucket(energy);
}
static uint32_t put(uint32_t state,uint32_t lo,uint32_t freq,unsigned bits,uint8_t *buf,int *pos){
    uint32_t max=((UNIT>>bits)<<8)*freq;
    while(state>=max){if(*pos<=4)return 0;buf[--*pos]=(uint8_t)state;state>>=8;}
    return (state/freq<<bits)+(state%freq)+lo;
}
static uint32_t renorm(uint32_t state,const uint8_t *data,int size,int *pos){
    while(state<UNIT){if(*pos>=size)return 0; state=(state<<8)|data[(*pos)++];}
    return state;
}
API int pack_ref(const uint16_t *symbols,const uint16_t *contexts,int n,const uint16_t *cdf,uint8_t *data,int capacity){
    int pos=capacity;uint32_t state=UNIT;
    for(int i=n-1;i>=0;i--){
        int v=symbols[i],shift=0,t=v;
        while(t>=8){t>>=1;shift++;}
        if(shift){state=put(state,v&((1<<shift)-1),1,shift,data,&pos);if(!state)return -1;}
        int symbol=t+4*shift;
        const uint16_t *row=cdf+contexts[i]*(SYMBOLS+1);
        state=put(state,row[symbol],row[symbol+1]-row[symbol],PREC,data,&pos);
        if(!state)return -2;
    }
    if(pos<4)return -3;
    pos-=4;memcpy(data+pos,&state,4);return pos;
}

static void scale_features(const int16_t *p,const int16_t *z,int h,int w,int r,int c,
                           const int *errors,int contrast,int center,uint8_t *f){
    int i=r*w+c,r0=r&~1,r1=(r+1)&~1,c0=c&~1,c1=(c+1)&~1;
    int a=even_point(p,h,w,r0,c0),b=even_point(p,h,w,r0,c1);
    int d=even_point(p,h,w,r1,c0),e=even_point(p,h,w,r1,c1);
    int left=c?point(p,h,w,r,c-1):center,n=r?point(p,h,w,r-1,c):left;
    int nw=r&&c?p[i-w-1]:n, ne=r&&c+1<w?p[i-w+1]:n;
    int horizontal=0, vertical=0, window=0;
    for(int k=1;k<=4;k++){
        if(c>=k)horizontal+=abs(errors[i-k]);
        if(r>=k)vertical+=abs(errors[i-k*w]);
    }
    for(int dr=1;dr<=3 && dr<=r;dr++){
        for(int dc=-3;dc<=3;dc++){
            if(c+dc>=0 && c+dc<w)window+=abs(errors[i-dr*w+dc]);
        }
    }
    int near=(r?abs(errors[i-w]):0)+(c?abs(errors[i-1]):0);
    int diag=(r&&c?abs(errors[i-w-1]):0)+(r&&c+1<w?abs(errors[i-w+1]):0);
    int zag=z?abs(point(z,h,w,r,c)-(even_point(z,h,w,r0,c0)+even_point(z,h,w,r0,c1)+
                even_point(z,h,w,r1,c0)+even_point(z,h,w,r1,c1))/4):0;
    int left_outer=even_point(p,h,w,r0,c0-2),top_outer=even_point(p,h,w,r0-2,c0);
    int bottom=even_point(p,h,w,r1+2,c1),right=even_point(p,h,w,r1,c1+2);
    int val[16]={contrast,abs(a-b)+abs(d-e),abs(a-d)+abs(b-e),abs(a-b-d+e),
        abs(left-n),abs(ne-nw),abs((a+b+d+e)/4-center),abs(left_outer-a)+abs(top_outer-a),
        abs(bottom-e)+abs(right-e),near,diag,horizontal/3,vertical/3,window/14,
        zag,z?abs(point(z,h,w,r,c)-center):0};
    for(int j=0;j<16;j++) f[j]=(uint8_t)bucket(val[j]);
    f[16]=(uint8_t)(ctx_for(center,0)/32);
    f[17]=(uint8_t)((r&1)?((c&1)?2:1):0);
}

static int learned_context(const uint8_t *f,const int16_t *weights){
    int group=f[16]*3+f[17];
    const int16_t *row=weights+group*17;
    int v=row[0];
    for(int j=0;j<16;j++)v+=(int)row[1+j]*f[j];
    return f[16]*32+clip((v+32)/64,0,31);
}

API void contexts_from_features(const uint8_t *f,int n,const int16_t *weights,uint16_t *out){
    for(int i=0;i<n;i++)out[i]=(uint16_t)learned_context(f+(size_t)i*18,weights);
}

API int refine_with_scale(int decode,int16_t *p,const int16_t *z,const uint8_t *mask,int h,int w,
                     const int16_t *coeff,uint16_t *symbols,uint16_t *contexts,const uint16_t *cdf,
                     const uint8_t *data,int size,uint8_t *features,const int16_t *weights){
    int *errors=calloc((size_t)h*w,sizeof(int));
    if(!errors)return -1;
    int n=0,pos=4,rc=0;uint32_t state=UNIT;
    if(decode){if(size<4){free(errors);return -2;}memcpy(&state,data,4);if(state<UNIT){free(errors);return -2;}}
    for(int r=0;r<h;r++)for(int c=0;c<w;c++){
        if(!((r|c)&1))continue;
        int i=r*w+c;
        if(!mask[i]){if(decode)p[i]=BACKGROUND_VALUE;continue;}
        int32_t x[DIMS];int g,contrast;
        int center=design_at(p,z,h,w,r,c,x,&g,&contrast);
        int64_t dot=128;
        for(int j=0;j<DIMS;j++)dot+=(int64_t)x[j]*coeff[g*DIMS+j];
        center=clip(center+(int)(dot/256-(dot%256<0)),-32768,32767);
        int e1=c?errors[i-1]:0, e2=r?errors[i-w]:0;
        int e3=r&&c?errors[i-w-1]:0, e4=r&&c+1<w?errors[i-w+1]:0;
        int e5=c>1?errors[i-2]:0,e6=r>1?errors[i-2*w]:0;
        int q=(2*abs(e1)+2*abs(e2)+abs(e3)+abs(e4)+abs(e5)+abs(e6))/6;
        int activity=(contrast+4)/8+q;
        int ctx=ctx_for(center,activity);
        if(features || weights){
            uint8_t local[18];
            uint8_t *f=features?features+(size_t)n*18:local;
            scale_features(p,z,h,w,r,c,errors,contrast,center,f);
            if(weights)ctx=learned_context(f,weights);
        }
        if(decode){
            const uint16_t *row=cdf+ctx*(SYMBOLS+1);
            int value=state&((1<<PREC)-1), lo=0,hi=SYMBOLS;
            while(hi-lo>1){int mid=(hi+lo)/2;if(row[mid]<=value)lo=mid;else hi=mid;}
            state=renorm((row[lo+1]-row[lo])*(state>>PREC)+value-row[lo],data,size,&pos);
            if(!state || lo>59){rc=-3;goto end;}
            int shift=lo<8?0:(lo/4-1),v=(lo-4*shift)<<shift;
            if(shift){v+=state&((1<<shift)-1);state=renorm(state>>shift,data,size,&pos);if(!state){rc=-4;goto end;}}
            int delta=v&1?-(v+1)/2:v/2;
            int raw=(center+delta)&65535;p[i]=(int16_t)(raw>32767?raw-65536:raw);
        }else{
            int v=((int)p[i]-center)&65535;
            int delta=v>32767?v-65536:v;
            symbols[n]=(uint16_t)(delta<0?-2*delta-1:2*delta);contexts[n]=(uint16_t)ctx;
        }
        n++;errors[i]=p[i]-center;
    }
    if(decode && (state!=UNIT || pos!=size)){rc=-5;goto end;}
    rc=n;
end:free(errors);return rc;
}

API int refine_plane(int decode,int16_t *p,const int16_t *z,const uint8_t *mask,int h,int w,
                     const int16_t *coeff,uint16_t *symbols,uint16_t *contexts,const uint16_t *cdf,
                     const uint8_t *data,int size){
    return refine_with_scale(decode,p,z,mask,h,w,coeff,symbols,contexts,cdf,data,size,NULL,NULL);
}
