// R76. FP32 distance from row G[p,:] in exactly the R12 orientation.
#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>

namespace {
constexpr int N = 576;
using Values = std::array<float, N>;
enum Mode { Source, Peak, Target, Frozen, Rotate, Joint, JointFrozen };
}  // namespace

extern "C" const char* penalty_source() noexcept { return PENALTY_SHA; }

// Arrays f, z, h and terminal are row-major. Their row names are in source_penalty.py.
// f[6,:k-1] is provided by the caller for Rotate. The other modes emit this schedule.
extern "C" int penalty_select(int n, int k, int mode, const float* a, const float* g,
                             std::int64_t* order, float* f, std::int32_t* z,
                             double* h, float* terminal) noexcept {
    if (n<1 || n>N || k<1 || k>n || mode<Source || mode>JointFrozen) return 1;
    const bool frozen = mode==Frozen || mode==JointFrozen;
    const float inf = std::numeric_limits<float>::infinity();
    Values u{}, closest{}, active_d{}, nearest_cost{}, best{}, source_d{};
    std::array<int, N> origin{};
    std::array<bool, N> used{};
    std::copy_n(a,n,u.begin());
    closest.fill(inf);
    active_d.fill(inf);
    nearest_cost.fill(inf);
    best.fill(inf);
    float *schedule=f+6*k;
    for (int t=0;t<k;++t) {
        const int p=static_cast<int>(std::max_element(u.begin(),u.begin()+n)-u.begin());
        if (used[p]) return 2;
        order[t]=p;
        used[p]=true;
        f[t]=u[p];
        f[k+t]=t ? best[p] : -1.f;
        f[2*k+t]=t ? source_d[p] : -1.f;
        f[3*k+t]=t ? closest[p] : -1.f;
        f[4*k+t]=t ? nearest_cost[p] : -1.f;
        f[5*k+t]=t ? active_d[p] : -1.f;
        z[t]=a[p]<best[p] ? -1 : (a[p]>best[p] ? 1 : 0);
        z[k+t]=t ? static_cast<int>(order[origin[p]]) : -1;
        z[2*k+t]=t ? origin[p]+1 : 0;
        z[3*k+t]=a[p]>best[p] && source_d[p]>active_d[p] && best[p]<nearest_cost[p];
        h[t]=double(std::min(a[p],active_d[p]))-double(u[p]);
        u[p]=-inf;  // -1 is a legal winner score.

        // Exactly k-1 update slots. The final center still contributes to the common J cost.
        const bool update = t+1<k && (!frozen || t==0);
        float offset=-1.f;
        if (update) {
            switch (mode) {
                case Source: case Frozen: offset=a[p]; break;
                case Peak: offset=a[order[0]]; break;
                case Target: break;  // per-target offset, no scalar schedule
                case Rotate: offset=schedule[t]; break;
                case Joint: case JointFrozen: offset=0.f; break;
            }
        }
        schedule[t]=offset;
        int changed=0;
        double reduction=0.;
        for (int i=0;i<n;++i) if (!used[i]) {
            const float d=1.f-std::clamp(g[p*n+i],-1.f,1.f);
            closest[i]=std::min(closest[i],d);
            if (!update) continue;
            const float q=d-(mode==Target ? a[i] : offset);
            if (d<active_d[i]) {
                active_d[i]=d;
                nearest_cost[i]=q;
            } else if (d==active_d[i]) {
                nearest_cost[i]=std::min(nearest_cost[i],q);
            }
            // Earliest proposal wins a tie, even if the anomaly cap is tighter.
            if (q<best[i]) {
                best[i]=q;
                origin[i]=t;
                source_d[i]=d;
            }
            if (q<u[i]) {
                ++changed;
                reduction+=double(u[i])-double(q);
                u[i]=q;
            }
        }
        z[4*k+t]=changed;
        h[k+t]=reduction;
    }
    for (int i=0;i<n;++i) {
        terminal[i]=used[i] ? 0.f : u[i];
        terminal[n+i]=used[i] ? 0.f : std::min(a[i],closest[i]);
    }
    return 0;
}
