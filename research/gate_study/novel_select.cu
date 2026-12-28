#include <cuda_runtime.h>
#include <math.h>

// One block per (plan, target), one warp per trajectory, 80 contiguous float2 points.
__global__ void insert(const float2 *base, const float2 *extra, const float *prob,
                       const float *score, float2 *output, int pitch, float limit) {
    const int row=blockIdx.x, tid=threadIdx.x, mode=tid/32, lane=tid%32;
    base+=row*480; extra+=row*320; prob+=row*6; score+=row*pitch;
    const float2 *path=mode<6 ? base+mode*80 : extra+(mode-6)*80;
    __shared__ int label[10], choice, slot;
    __shared__ float costs[36];
    float2 end=path[79];
    int last=-1, moving=0;
    for(int t=lane;t<80;t+=32){
        float2 xy=path[t];
        float dx=end.x-xy.x,dy=end.y-xy.y;
        if(dx*dx+dy*dy>=16.f) last=t;
        if(xy.x*xy.x+xy.y*xy.y>4.f) moving=1;
    }
    last=__reduce_max_sync(0xffffffff,last);
    moving=__any_sync(0xffffffff,moving);
    if(lane==0){
        float2 from=last<0?make_float2(0,0):path[last];
        float angle=atan2f(end.y-from.y,end.x-from.x)*57.295779513f;
        label[mode]=!moving?0:fabsf(angle)>=145?6:fabsf(angle)>=35?4+(angle<0):
                    1+(end.y>=3)+2*(end.y<=-3);
    }
    __syncthreads();
    if(tid<36){
        int i=tid/6,j=tid%6;
        float dist=INFINITY;
        if(prob[i]<.1f && prob[i]<prob[j] && label[i]==label[j]){
            dist=0;
            for(int t=9;t<80;t+=10){
                float2 x=base[i*80+t],y=base[j*80+t];
                float dx=x.x-y.x,dy=x.y-y.y;
                dist+=dx*dx+dy*dy;
            }
        }
        costs[tid]=dist;
    }
    __syncthreads();
    if(tid==0){
        int candidate=-1,replace=-1;
        float high=-INFINITY,low=INFINITY;
        for(int i=0;i<4;i++){
            bool fresh=true;
            for(int j=0;j<6;j++) fresh&=label[6+i]!=label[j];
            if(fresh && score[i]>high){high=score[i]; candidate=i;}
        }
        for(int i=0;i<36;i++) if(costs[i]<low){low=costs[i];replace=i/6;}
        choice=candidate;
        slot=(candidate>=0 && low<=8*limit*limit)?replace:-1;
    }
    __syncthreads();
    for(int k=tid;k<480;k+=320)
        output[row*480+k]=k/80==slot ? extra[choice*80+k%80] : base[k];
}

extern "C" int run_select(const float2 *b,const float2 *e,const float *p,const float *s,
                          float2 *o,int rows,int pitch,float limit,cudaStream_t stream){
    insert<<<rows,320,0,stream>>>(b,e,p,s,o,pitch,limit);
    return cudaGetLastError();
}
