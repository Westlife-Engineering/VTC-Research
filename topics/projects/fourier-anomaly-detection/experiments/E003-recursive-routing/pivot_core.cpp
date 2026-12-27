// R73. Fixed-order FP64 pivots on the symmetrized, diagonally normalized input.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <vector>

namespace {
constexpr int N = 576;
constexpr double tau = 64.0 * std::numeric_limits<float>::epsilon();
enum Mode { Span, Line, Frozen };
using Values = std::array<double, N>;
using Mask = std::array<bool, N>;

double novelty(double raw) {
    return raw <= tau ? 0.0 : std::min(1.0, raw);
}

// A stalled diagonal is insufficient evidence for numerical rank exhaustion
// on an indefinite matrix. Check the entire remaining block at this point.
bool exhausted(const std::vector<double>& b, const std::vector<double>& l,
               const Mask& used, int n, int rank) {
    for (int i=0;i<n;++i) if (!used[i]) {
        for (int j=0;j<i;++j) if (!used[j]) {
            double value=b[i*n+j];
            for (int s=0;s<rank;++s) value-=l[s*n+i]*l[s*n+j];
            if (!std::isfinite(value) || std::abs(value)>2*tau) return false;
        }
    }
    return true;
}

int solve(int n, int k, int mode, int uniform, const float* a, const float* g,
          std::int64_t* order, double* score, double* value, int* active,
          double* remaining, double* bounds) {
    if (n<1 || n>N || k<1 || k>n || mode<Span || mode>Frozen ||
        (uniform!=0 && uniform!=1)) return 1;
    std::vector<double> b(n*n), l(mode==Span ? n*k : 0);
    Values raw{}, w{}, cost{}, column{};
    Mask used{};
    std::array<int,N> sorted{};
    bounds[0]=bounds[1]=1.;
    bounds[2]=0.;
    for (int i=0;i<n;++i) {
        const double di=g[i*n+i];
        if (!(di>0.) || !std::isfinite(di)) return 2;
        b[i*n+i]=1.;
        for (int j=0;j<i;++j) {
            double sym=(double(g[i*n+j])+double(g[j*n+i]))*.5;
            double c=sym/std::sqrt(di*double(g[j*n+j]));
            if (!std::isfinite(c) || c*c>1.+tau) return 3;
            b[i*n+j]=b[j*n+i]=c;
            bounds[2]=std::max(bounds[2],std::abs(c));
        }
        raw[i]=1.;
        w[i]=uniform ? 1. : double(a[i]);
        cost[i]=w[i];
    }

    const int first=static_cast<int>(std::max_element(a,a+n)-a);
    int count=n;
    for (int t=0;t<k;++t) {
        int p=t==0 ? first : (mode==Frozen ? sorted[t-1] :
                            static_cast<int>(std::max_element(cost.begin(),cost.begin()+n)-cost.begin()));
        if (used[p]) return 4;
        order[t]=p;
        score[t]=cost[p];
        value[t]=novelty(raw[p]);
        active[t]=count;
        used[p]=true;
        cost[p]=-1.;
        count-=value[t]>0.;
        // Terminal zero scores can only remain zero. Skip all pivot work on the suffix.
        if (t && (score[t]==0. || mode==Frozen)) continue;
        if (mode==Span) {
            double pivot=std::sqrt(raw[p]);
            if (!(pivot>0.) || !std::isfinite(pivot)) return 5;
            std::copy_n(b.data()+p*n,n,column.begin());
            for (int j=0;j<t;++j) {
                const double *prev=l.data()+j*n;
                const double factor=prev[p];
                for (int i=0;i<n;++i) column[i]-=prev[i]*factor;
            }
            for (int i=0;i<n;++i) if (!used[i]) {
                double x=column[i]/pivot;
                l[t*n+i]=x;
                raw[i]-=x*x;
            }
        } else {
            for (int i=0;i<n;++i) if (!used[i]) {
                double c=b[p*n+i];
                raw[i]=std::min(raw[i],1.-c*c);
            }
        }
        count=0;
        for (int i=0;i<n;++i) if (!used[i]) {
            if (!std::isfinite(raw[i]) || raw[i] < -tau || raw[i] > 1.+tau) return 6;
            bounds[0]=std::min(bounds[0],raw[i]);
            bounds[1]=std::max(bounds[1],raw[i]);
            double v=novelty(raw[i]);
            count+=v>0.;
            cost[i]=w[i]*v;
        }
        if (mode==Span && count==0 && !exhausted(b,l,used,n,t+1)) return 7;
        if (mode==Frozen) {
            std::iota(sorted.begin(),sorted.begin()+n,0);
            std::sort(sorted.begin(),sorted.begin()+n,[&](int i,int j) {
                return cost[i]>cost[j] || (cost[i]==cost[j] && i<j);
            });
        }
    }
    for (int i=0;i<n;++i) remaining[i]=used[i] ? 0. : novelty(raw[i]);
    return 0;
}
} // namespace

extern "C" const char* pivot_source() noexcept { return PIVOT_SHA; }

extern "C" int pivot_select(int n, int k, int mode, int uniform,
                            const float* a, const float* gram, std::int64_t* order, double* score,
                            double* novelty_out, int* active, double* remaining, double* bounds) noexcept {
    try {
        return solve(n,k,mode,uniform,a,gram,order,score,novelty_out,active,remaining,bounds);
    } catch (...) {
        return 8;
    }
}
