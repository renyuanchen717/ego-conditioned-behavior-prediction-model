#include <cuda_runtime.h>
#include <math.h>

// One block per target and plan. Reuse the scene's path bank across plans.
__global__ void pick(const float2 *base,const float2 *bank,const float *arc,
                     const float *score,const float *mat,float2 *out,int *index,int agents){
    int row=blockIdx.x, tid=threadIdx.x, m=tid/32, lane=tid%32;
    __shared__ float2 ctrl[144],points[18*80];
    __shared__ int label[24],winner;
    base+=row*480;
    bank+=(row%agents)*486;
    arc+=row*144;
    score+=row*18;
    if(tid<144){
        float j=fminf(arc[tid]*.5f,80.f);
        int lo=min(int(j),79);
        float a=j-lo;
        const float2 *p=bank+(tid/24)*81+lo;
        float2 x=p[0],y=p[1];
        ctrl[tid]=make_float2(fmaf(a,y.x-x.x,x.x),fmaf(a,y.y-x.y,x.y));
    }
    __syncthreads();
    if(m>=6){
        for(int t=lane;t<80;t+=32){
            float x=0,y=0;
            #pragma unroll
            for(int k=0;k<8;k++){
                float2 q=ctrl[(m-6)*8+k];
                x=fmaf(q.x,mat[k*80+t],x);
                y=fmaf(q.y,mat[k*80+t],y);
            }
            points[(m-6)*80+t]=make_float2(x,y);
        }
    }
    __syncthreads();
    const float2 *path=m<6?base+m*80:points+(m-6)*80;
    float2 end=path[79];
    int last=-1,moving=0;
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
        label[m]=!moving?0:fabsf(angle)>=145?6:fabsf(angle)>=35?4+(angle<0):
                    1+(end.y>=3)+2*(end.y<=-3);
    }
    __syncthreads();
    if(tid==0){
        int best=-1;
        float high=-INFINITY;
        for(int i=0;i<18;i++){
            bool fresh=true;
            for(int j=0;j<6;j++) fresh&=label[i+6]!=label[j];
            if(fresh && score[i]>high){best=i;high=score[i];}
        }
        winner=best;
        index[row]=best;
    }
    __syncthreads();
    if(tid<80)out[row*80+tid]=winner<0?make_float2(0,0):points[winner*80+tid];
}
extern "C" int run_pick(const float2 *b,const float2 *p,const float *a,const float *s,
    const float *m,float2 *o,int *i,int rows,int agents,cudaStream_t stream){
    pick<<<rows,768,0,stream>>>(b,p,a,s,m,o,i,agents);
    return cudaGetLastError();
}
