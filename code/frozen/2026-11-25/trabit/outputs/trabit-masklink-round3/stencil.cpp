#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#define EXPORT extern "C" __declspec(dllexport)
static const int ay[12]={-1,-1,1,1,-3,-3,3,3,-1,-1,1,1};
static const int ax[12]={-1,1,-1,1,-1,1,-1,1,-3,3,-3,3};
static const int by[12]={-1,1,0,0,-2,-2,2,2,-1,-1,1,1};
static const int bx[12]={0,0,-1,1,-1,1,-1,1,-2,2,-2,2};
static int at(const int16_t* img,int d,int h,int w,int z,int y,int x,int p) {
    if (z<0||z>=d||y<0||y>=h||x<0||x>=w) return p;
    int v=img[(z*h+y)*w+x];
    return v?v:p;
}
// Four matched-patch summaries for each reference and their local dispersion.
EXPORT void features(const int16_t* vol,int d,int h,int w,int z,int stage,const int32_t* pos,
    const int32_t* pred,int n,int32_t* out,int width,uint8_t* scale,int radius) {
    auto yy=stage?by:ay;
    auto xx=stage?bx:ax;
    for(int i=0;i<n;i++) {
        int y=pos[2*i],x=pos[2*i+1],p=pred[i];
        int32_t* a=out+(size_t)i*width;
        int idx=4,known[12];
        for (int j=0;j<12;j++) {known[j]=at(vol,d,h,w,z,y+yy[j],x+xx[j],p);a[idx++]=known[j]-p;}
        double variance=0, denom=0;
        for(int dz: {-1,1,-2,2}) {
            for(int dy=-1;dy<=1;dy++) for(int dx=-1;dx<=1;dx++) a[idx++]=at(vol,d,h,w,z+dz,y+dy,x+dx,p)-p;
            for(int j=0;j<4;j++) a[idx++]=at(vol,d,h,w,z+dz,y+2*by[j],x+2*bx[j],p)-p;
            double total[2]={},raw[2]={},local[2]={},sq=0;
            for(int dy=-radius;dy<=radius;dy++) for(int dx=-radius;dx<=radius;dx++) {
                int v=at(vol,d,h,w,z+dz,y+dy,x+dx,0);
                if(!v) continue;
                int diff[4],cost=0,sum=0;
                for(int j=0;j<4;j++) {
                    diff[j]=known[j]-at(vol,d,h,w,z+dz,y+dy+yy[j],x+dx+xx[j],p);
                    cost+=std::abs(diff[j]); sum+=diff[j];
                }
                double adj=v+.5*(sum-*std::max_element(diff,diff+4)-*std::min_element(diff,diff+4));
                for(int band=0;band<2;band++) {
                    double t=(band?48.:12.)+.25*cost;
                    double wt=1./(t*t*t);
                    total[band]+=wt;raw[band]+=wt*v;local[band]+=wt*adj;
                    if(!band) sq+=wt*adj*adj;
                }
            }
            for(int j=0;j<2;j++) {
                a[idx++]=total[j]?(int)std::nearbyint(raw[j]/total[j])-p:0;
                a[idx++]=total[j]?(int)std::nearbyint(local[j]/total[j])-p:0;
            }
            if(total[0]) {
                double avg=local[0]/total[0];
                variance+=total[0]*std::max(0.,sq/total[0]-avg*avg);
                denom+=total[0];
            }
        }
        // Interpolation along opposite spatial directions in the two adjacent planes.
        for(int dist=1;dist<=2;dist++) {
            double sum[2]={},weight[2]={};
            for(int dy=-1;dy<=1;dy++) for(int dx=-1;dx<=1;dx++) {
                int l=at(vol,d,h,w,z-dist,y+dy,x+dx,0),r=at(vol,d,h,w,z+dist,y-dy,x-dx,0);
                if(!l||!r) continue;
                for(int b=0;b<2;b++) {
                    double t=(b?64.:16.)+std::abs(l-r);
                    double wt=1./(t*t);sum[b]+=wt*.5*(l+r);weight[b]+=wt;
                }
            }
            for(int b=0;b<2;b++) a[idx++]=weight[b]?(int)std::nearbyint(sum[b]/weight[b])-p:0;
        }
        scale[i]=(uint8_t)std::clamp((int)std::nearbyint(std::log2(1.+std::sqrt(denom?variance/denom:0.))),0,10);
    }
}
// The last columns are causal samples from earlier positions of this phase.
EXPORT void recover(const int32_t* symbols,const int32_t* p,const int32_t* estimate,const int64_t* dot,
                    const int16_t* coef,const int32_t* ids,const int32_t* neighbor,
                    int n,int width,int count,int32_t* y) {
    for(int i=0;i<n;i++) {
        int64_t acc=dot[i];
        auto c=coef+(size_t)ids[i]*width+width-count;
        for(int j=0;j<count;j++) {
            int k=neighbor[(size_t)i*count+j];
            if(k>=0) acc+=(int64_t)c[j]*(y[k]-p[i]);
        }
        int pred=std::clamp((int)(p[i]+((acc+64)>>7)),-32768,32767);
        y[i]=(int16_t)(symbols[i]+pred);
    }
}
