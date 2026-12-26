// Inputs and scratch owned by PyTorch. No CUDA context, allocator or extra stream here.
// All response values are finite nonnegative binary32 with canonical +0.
#include <cuda_runtime.h>
#include <cub/cub.cuh>
#include <cstdint>

using U = unsigned int;
constexpr int B = 256;

extern "C" int radix(void *temp, size_t *bytes, U *source, U *dest, int n, cudaStream_t stream){
    return cub::DeviceRadixSort::SortKeysDescending(temp, *bytes, source, dest, n, 0, 32, stream);
}

struct Odd {
    __device__ bool operator()(const U &k) const { return (k&1u) != 0u; }
};

extern "C" int positives(void *temp, size_t *bytes, U *data, U *dest, int *size, int n, cudaStream_t stream){
    return cub::DeviceSelect::If(temp, *bytes, data, dest, size, n, Odd{}, stream);
}

// First index after all keys >= value in a descending array.
__device__ int after(const U *a, int length, U value){
    int lo=0;
    while (lo < length) {
        int mid = lo + (length-lo)/2;
        if (a[mid] >= value) lo = mid+1;
        else length = mid;
    }
    return lo;
}

__global__ void contributions(const U *packed, int n, const U *pos, int np, double *terms){
    int i = threadIdx.x + blockIdx.x * blockDim.x;
    if (i < np) {
        // Only one record per distinct positive score. Both labels count at its threshold.
        U v = pos[i];
        if (i && pos[i-1]==v) {terms[i] = 0; return;}
        int last = (i+1==np || pos[i+1]!=v) ? i+1 : after(pos,np,v);
        int count = after(packed,n,v-1);
        terms[i] = double(last-i) * double(last)/double(count);
    }
}

extern "C" int ap_terms(U *packed, int n, U *pos, int np, double *terms, cudaStream_t stream){
    contributions<<<(np+B-1)/B,B,0,stream>>>(packed,n,pos,np,terms);
    return cudaGetLastError();
}

// The exclusive row integral of (strictly greater, tied) fits two 16-bit
// fields. There is no carry from the low field even over a complete row.
__global__ void row_integral(const U *source, const U *sorted, U *out, int w, int h,
                             const int *kth, int *meta){
    using Scan = cub::BlockScan<U, B>;
    __shared__ typename Scan::TempStorage storage;
    int y = blockIdx.x, j = blockIdx.y;
    U v = sorted[kth[j]];
    if (y==0 && threadIdx.x==0) {
        int greater = after(sorted,w*h,v+1), total = after(sorted,w*h,v);
        meta[4*j] = greater;
        meta[4*j+1] = total-greater;
        meta[4*j+2] = (sorted[0]==sorted[w*h-1]);
        meta[4*j+3] = (sorted[0] >= 0x7f800000u);
    }
    int a=y*w;
    U *row=out+(j*h+y)*(w+1);
    U prefix=0;
    if (threadIdx.x==0) row[0]=0;
    for (int i=0;i<w;i+=B) {
        int x=i+threadIdx.x;
        U value=0;
        if(x<w) {
            U p = source[a+x];
            value = (p>v?1u:(p==v?65536u:0u));
        }
        U partial, aggregate;
        Scan(storage).InclusiveSum(value,partial,aggregate);
        if(x<w) row[x+1] = prefix+partial;
        prefix += aggregate;
        __syncthreads();
    }
}

__global__ void windows(const U *rows, int w, int h, const int *coords, int *counts){
    using Reduce = cub::BlockReduce<int, B>;
    __shared__ typename Reduce::TempStorage storage;
    int i=blockIdx.x;
    int x=coords[i*4], y=coords[i*4+1], side=coords[i*4+2], j=coords[i*4+3];
    const U *begin = rows+((j*h+y)*(w+1)+x);
    int gt=0, eq=0;
    for(int row=threadIdx.x;row<side;row+=B){
        int pos=row*(w+1);
        U pair=begin[pos+side]-begin[pos];
        gt+=pair&65535u;
        eq+=pair>>16;
    }
    int one=Reduce(storage).Sum(gt);
    if(threadIdx.x==0) counts[2*i]=one;
    __syncthreads();
    int two=Reduce(storage).Sum(eq);
    if(threadIdx.x==0) counts[2*i+1]=two;
}

extern "C" int measure(U *source, U *sorted, U *rows, int w, int h, int *kth, int nhot,
                       int *coords, int nwin, int *out, cudaStream_t stream){
    row_integral<<<dim3(h,nhot),B,0,stream>>>(source,sorted,rows,w,h,kth,out);
    windows<<<nwin,B,0,stream>>>(rows,w,h,coords,out+4*nhot);
    return cudaGetLastError();
}

// Center-aligned interpolation. Computing the source index as an exact integer
// fraction avoids sampling a spurious neighbor at an exactly aligned center.
__device__ void axis(int i, int in, int out, int &a, int &b, float &p) {
    int numerator = max(0,min((in-1)*2*out, (2*i+1)*in - out));
    a = numerator / (2*out);
    b = min(in-1,a+1);
    p = float(numerator % (2*out))/float(2*out);
}

__global__ void bilinear(const float *source,float *dest,int n,int h,int w,int oh,int ow){
    int i = blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n*oh*ow) return;
    int x1,x2,y1,y2;
    float p,q;
    axis(i%ow,w,ow,x1,x2,p);
    axis((i/ow)%oh,h,oh,y1,y2,q);
    const float *a=source+(i/(ow*oh))*h*w;
    float f=a[y1*w+x1], g=a[y2*w+x1];
    f=fmaf(p,a[y1*w+x2]-f,f);
    g=fmaf(p,a[y2*w+x2]-g,g);
    dest[i] = fmaf(q,g-f,f);
}

extern "C" int restore(float *source,float *dest,int n,int h,int w,int oh,int ow,cudaStream_t stream){
    bilinear<<<(n*oh*ow+B-1)/B,B,0,stream>>>(source,dest,n,h,w,oh,ow);
    return cudaGetLastError();
}
