#include <cuda_runtime.h>
#include <math.h>
// Each lane handles one native knot. All plans share the 22 static features.
__global__ void fill(const float* fixed,const float2* knots,const float2* plans,
                     float* f,int targets,int rows) {
    int tid=threadIdx.x+blockDim.x*blockIdx.x;
    if(tid>=rows*8)return;
    int row=tid/8, t=tid%8, local=row%(targets*6);
    float2 x=knots[local*8+t];
    const float2* q=plans+(row/6)*8;
    float* out=f+row*54;
    for(int j=t;j<22;j+=8)out[j]=fixed[local*22+j];
    out[22+t*2]=(x.x-q[t].x)/30.f;
    out[23+t*2]=(x.y-q[t].y)/30.f;
    float best=INFINITY;
    int pick=0;
    #pragma unroll
    for(int j=0;j<8;j++){
        float dx=x.x-q[j].x,dy=x.y-q[j].y;
        float dist=sqrtf(dx*dx+dy*dy);
        if(dist<best){best=dist;pick=j;}
    }
    out[38+t]=best/30.f;
    out[46+t]=(pick-t)*.125f;
}

extern "C" int run_features(const float* fixed,const float2* knots,const float2* plans,
                            float* out,int targets,int rows,cudaStream_t stream){
    fill<<<(rows*8+255)/256,256,0,stream>>>(fixed,knots,plans,out,targets,rows);
    return cudaGetLastError();
}
