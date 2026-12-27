// D71. CPU only. One support Gram, stable per-image lists, then sparse leave-one-donor trials.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <omp.h>

namespace {
constexpr int K = 10;
struct Hit {
    float d;
    int row;
    bool operator<(const Hit& b) const {
        return d < b.d || (d == b.d && row < b.row);
    }
};
using Ten = std::array<int,K>;

struct Geometry {
    const double *x, *g;
    int n, width, q;
    double eps;

    // Both sets contain ten rows. Expand the unnormalized residual dot product.
    double cross(const int *a, const int *b) const {
        const double *line = g + q*n;
        double val = 0.;
        for (int i=0;i<K;++i) {
            const double *v = g + a[i]*n;
            double sum = 0.;
            for (int j=0;j<K;++j) sum += v[b[j]];
            val += sum - K*(line[a[i]]+line[b[i]]);
        }
        return line[q] + val/(K*K);
    }

    // Avoid subtracting nearly equal Gram terms near the historical fallback.
    double direct(const int *a, const int *b) const {
        double uu=0., vv=0., uv=0., uq=0., vq=0., qq=0.;
        for (int col=0;col<width;++col) {
            double z=x[q*width+col], u=0., v=0.;
            for (int j=0;j<K;++j) {
                u+=x[a[j]*width+col];
                v+=x[b[j]*width+col];
            }
            u=z-u/K;
            v=z-v/K;
            uu+=u*u; vv+=v*v; uv+=u*v;
            uq+=u*z; vq+=v*z; qq+=z*z;
        }
        if (std::sqrt(uu)<eps) { uu=qq; uv=vq; uq=qq; }
        if (std::sqrt(vv)<eps) { vv=qq; uv=uq; }
        return uv/std::sqrt(uu*vv);
    }

    double loss(const int *a, double uu, const int *b) const {
        if (std::equal(a,a+K,b)) return 0.;
        double vv=cross(b,b);
        double c=std::min(uu,vv)<=1.e-8 ? direct(a,b) : cross(a,b)/std::sqrt(uu*vv);
        return 1.-std::clamp(c,-1.,1.);
    }
};
}

extern "C" const char* d71_source() { return D71_SHA; }

// Each donor contributes at most ten rows to any subset's top ten. Store just those rows.
extern "C" int d71_rank(int images, int cells, const double *gram, int *lists, float *nearest) {
    if (images<2 || images>32 || cells<K || cells>576) return -1;
    const int n=images*cells;
    int threads=0;
    #pragma omp parallel num_threads(4)
    {
        #pragma omp single
        { threads=omp_get_num_threads(); }
        #pragma omp for schedule(static)
        for (int q=0;q<n;++q) {
            std::array<Hit,32*K> all;
            int pos=0;
            const double *row=gram+q*n;
            for (int d=0;d<images;++d) {
                if (q/cells==d) {
                    nearest[q*images+d]=std::numeric_limits<float>::infinity();
                    continue;
                }
                Hit *p=all.data()+pos;
                std::fill_n(p,K,Hit{std::numeric_limits<float>::infinity(),n});
                for (int j=d*cells;j<(d+1)*cells;++j) {
                    float dist=1.f-std::clamp(static_cast<float>(row[j]),-1.f,1.f);
                    if (dist>=p[K-1].d) continue;
                    int t=K-1;
                    while (t && dist<p[t-1].d) { p[t]=p[t-1]; --t; }
                    p[t]={dist,j};
                }
                nearest[q*images+d]=p[0].d;
                pos+=K;
            }
            std::sort(all.begin(),all.begin()+pos);
            for (int j=0;j<pos;++j) lists[q*pos+j]=all[j].row;
        }
    }
    return threads;
}

// Inputs are private, already range-checked buffers. The caller reduces trials in fixed query order.
extern "C" int d71_trial(int images, int cells, int width, const double *x, const double *gram,
                         const int *lists, const int *keep, double eps, int trial,
                         int *chosen, double *error, double *cost) {
    if (images<2 || images>32 || cells<K || cells>576 || width<=0 || width>3584) return -1;
    if (std::count(keep,keep+images,1)<2+trial) return -2;
    int n=images*cells, stride=(images-1)*K;
    int invalid=0;
    #pragma omp parallel for num_threads(4) schedule(static) reduction(|:invalid)
    for (int q=0;q<n;++q) {
        Geometry m{x,gram,n,width,q,eps};
        const int *full=lists+q*stride;
        std::array<int,2*K> top;
        int ct=0, need=trial ? 2*K : K;
        for (int j=0;j<stride && ct<need;++j)
            if (keep[full[j]/cells]) top[ct++]=full[j];
        if (ct!=need) { invalid=1; continue; }
        std::copy_n(top.begin(),K,chosen+q*K);
        double norm=m.cross(full,full);
        double base=m.loss(full,norm,top.data());
        error[q]=base;
        if (!trial) continue;
        double *out=cost+q*images;
        std::fill_n(out,images,base);
        uint32_t tested=0;
        for (int i=0;i<K;++i) {
            int d=top[i]/cells;
            uint32_t bit=uint32_t(1)<<d;
            if (tested&bit) continue;
            tested |= bit;
            // At most ten of twenty entries belong to d.
            Ten alt;
            int count=0;
            for (int v:top) if (v/cells!=d) {
                alt[count++]=v;
                if (count==K) break;
            }
            if (count!=K) { invalid=1; break; }
            out[d]=m.loss(full,norm,alt.data());
        }
    }
    return invalid;
}
