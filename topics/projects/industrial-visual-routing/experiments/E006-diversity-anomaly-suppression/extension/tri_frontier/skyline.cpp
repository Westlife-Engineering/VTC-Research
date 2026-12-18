// Exact maxima. Rows 0..3 are integer alarms oriented upward; 4..6 are integer ranks.
// Rows passed in as references retain their original identifiers through all comparisons.
#include <algorithm>
#include <array>
#include <cstdint>
#include <map>
#include <numeric>
#include <vector>
using Id = int32_t;
using Val = int64_t;
using Point = std::array<Val,7>;
struct Bucket { Id head; std::vector<Id> keep; };

inline bool same(const Point& a,const Point& b) {
    return std::equal(a.begin(),a.begin()+4,b.begin());
}
inline bool dominates4(const Point& a,const Point& b) {
    return a[0]>=b[0] && a[1]>=b[1] && a[2]>=b[2] && a[3]>=b[3];
}
inline bool dominates3(const Point& a,const Point& b) {
    return a[4]>=b[4] && a[5]>=b[5] && a[6]>=b[6];
}
extern "C" void order7(const Point *data, Id n, Id *dst) {
    std::iota(dst,dst+n,0);
    std::sort(dst,dst+n,[&](Id i,Id j){
        return data[i]==data[j] ? i<j : data[i]>data[j];
    });
}

// Output columns, in sorted order: tie representative; witnesses for alarm-only,
// within-alarm, global domination. -1 is undominated; ties inherit all witnesses.
extern "C" int maxima(const Point *data,const Id *ix,Id n,Id (*out)[4]) {
    std::vector<Bucket> prior;
    for (Id i=0,e=0; i<n; i=e) {
        const Id h=ix[i];
        const auto &ref=data[h];
        if(i && !(data[ix[i-1]]>ref)) return 1;
        while (e<n && same(ref,data[ix[e]])) ++e;
        std::vector<const Bucket*> higher;
        for (auto const &g: prior) if (dominates4(data[g.head],ref)) higher.push_back(&g);
        const Id witness=higher.empty() ? -1 : higher.front()->head;
        // Descending first rank means only the upper envelope of (second,third)
        // among earlier points in this bucket can dominate the next observation.
        std::map<Val,Id> skyline;
        Bucket current{h,{}};
        for (Id j=i,t=i;j<e;j=t) {
            const Id u=ix[j];
            const auto &q=data[u];
            if(j>i && !(data[ix[j-1]]>q)) return 2;
            while (t<e && data[ix[t]]==q) ++t;
            Id local=-1,all=-1;
            auto it=skyline.lower_bound(q[5]);
            if(it!=skyline.end() && data[it->second][6]>=q[6]) {
                local=it->second;
                all=local;
            } else {
                if(it!=skyline.end() && it->first==q[5]) it=skyline.erase(it);
                while(it!=skyline.begin() && data[std::prev(it)->second][6]<=q[6]) {
                    it=skyline.erase(std::prev(it));
                }
                skyline.emplace_hint(it,q[5],u);
                for(auto g: higher) {
                    for(auto k:g->keep) {
                        if (data[k][4]<q[4]) break;
                        if (dominates3(data[k],q)) { all=k; break; }
                    }
                    if(all!=-1) break;
                }
                if(all==-1) current.keep.push_back(u);
            }
            for(Id k=j;k<t;k++) {
                out[k][0]=u;
                out[k][1]=witness;
                out[k][2]=local;
                out[k][3]=all;
            }
        }
        // If all rows of this bucket have global witnesses, the latter also
        // dominate in four dimensions. Discarding the bucket preserves transitivity.
        if(!current.keep.empty()) prior.push_back(std::move(current));
    }
    return 0;
}

// Independent antichain verification. Use the opposite traversal order, and no
// pruning by ranks. Dominated rows have separately checked constructive witnesses.
extern "C" int antichain(const Point *data,const Id *ix,Id n,Id scope) {
    for(Id i=n-1;i>0;--i) {
        const auto &q=data[ix[i]];
        for(Id j=i-1;j>=0;--j) {
            const auto &p=data[ix[j]];
            if (scope==2 && !same(p,q)) break;
            if (dominates4(p,q) && (scope==1 || dominates3(p,q))) return 1;
        }
    }
    return 0;
}
