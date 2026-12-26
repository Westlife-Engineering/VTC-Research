// Exact search for 10-component descriptors. One warp per query and reference
// tile. The second reduction in torch.min keeps the earliest equal tile.
#include <cuda_runtime.h>
#include <climits>
#include <cmath>

__global__ void exhaustive10(const float* q, const float* bank, int n, int m,
                             float* values, int* indices) {
    const int i = blockIdx.y * 8 + threadIdx.y;
    if (i >= n) return;
    float a[10];
    #pragma unroll
    for(int d=0; d<10; ++d) a[d] = q[i*10+d];
    float best=INFINITY;
    int arg=INT_MAX;
    #pragma unroll
    for(int t=0; t<16; ++t) {
        int j=blockIdx.x*512 + threadIdx.x + t*32;
        if (j<m) {
            float v=0.0f;
            #pragma unroll
            for(int d=0; d<10; ++d) {
                float z=a[d] - bank[d*m+j];
                v=__fmaf_rn(z,z,v);
            }
            v=__fsqrt_rn(v);
            if (v<best) { best=v; arg=j; }
        }
    }
    #pragma unroll
    for (int s=16; s>0; s/=2) {
        float d=__shfl_down_sync(0xffffffffu,best,s);
        int j=__shfl_down_sync(0xffffffffu,arg,s);
        if (d<best || (d==best && j<arg)) { best=d; arg=j; }
    }
    if (threadIdx.x==0) {
        int p=i*gridDim.x+blockIdx.x;
        values[p]=best;
        indices[p]=arg;
    }
}

extern "C" int exhaustive(const float *q, const float *bank, int n, int m,
                          float *values, int *indices, cudaStream_t stream) {
    dim3 grid((m+511)/512,(n+7)/8);
    exhaustive10<<<grid,dim3(32,8),0,stream>>>(q,bank,n,m,values,indices);
    return cudaGetLastError();
}
