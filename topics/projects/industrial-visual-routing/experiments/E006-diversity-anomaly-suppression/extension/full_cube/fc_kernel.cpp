// Exact P40 order statistics and rank comparisons for three independently selected actions.
#include <algorithm>
#include <cstdint>
#include <vector>
#include <new>
#include <limits>

namespace {
using i16 = std::int16_t;
using u32 = std::uint32_t;
using u8 = std::uint8_t;

struct Alert {
    i16 raw_micro, raw_fp, inc_micro, inc_fp, strict_micro, strict_fp;
};
static_assert(sizeof(Alert)==6*sizeof(i16));
struct Event {u32 code, sample, cell;};

// Visit decreasing score blocks. No ordering within a tie is assumed.
template<class F> void events(int a, int rows, int bins, const u32* score, const u8* group, F visit) {
    std::vector<u32> offset(bins+1);
    std::vector<Event> stream(std::size_t(a)*rows);
    for (std::size_t j=0; j<stream.size(); ++j) ++offset[score[j]+1];
    for (int k=0;k<bins;++k) offset[k+1]+=offset[k];
    auto ptr=offset;
    for (int r=0;r<rows;++r) for (int i=0;i<a;++i) {
        const u32 code=score[r*a+i];
        stream[ptr[code]++]={code, u32(r), u32(group[r]*a+i)};
    }
    for (int k=bins-1;k>=0;--k)
        if (offset[k+1]>offset[k])
            visit(stream.data()+offset[k],stream.data()+offset[k+1]);
}
}

// top is the k largest scores in each branch/arm in decreasing order with zero padding.
// Valid threshold codes begin at one. The k-th largest of a multiset union equals
// the k-th largest of the union of its k-long prefixes, also in the presence of ties.
extern "C" int cube_alarms(int a,int k,int codes,const u32* top,const Alert* table,Alert* out) {
    if (a<=0 || k<=0 || codes<=0) return 1;
    try {
        std::vector<u32> merged(k);
        constexpr auto inf=std::numeric_limits<u32>::max();
        for(int l=0;l<a;++l) for(int u=0;u<a;++u) {
            auto left=top+l*k;
            auto right=top+(a+u)*k;
            for (int i=0;i<k;++i) merged[i]=*left>=*right ? *left++ : *right++;
            const auto lh=table+l*codes;
            const auto uh=table+(a+u)*codes;
            for (int b=0;b<a;++b,++out) {
                const auto other=top+(2*a+b)*k;
                int lo=0,hi=k;
                while(lo<hi) {
                    const int m=(lo+hi)/2;
                    if (merged[k-m-1]>=other[m]) hi=m;
                    else lo=m+1;
                }
                const auto value=std::min(lo==k?inf:merged[k-lo-1],lo==0?inf:other[lo-1]);
                if (!value || value>u32(codes)) return 2;
                const auto& x=lh[value-1];
                const auto& y=uh[value-1];
                const auto& z=table[(2*a+b)*codes+value-1];
                #define SUM(f) out->f+=x.f+y.f+z.f
                SUM(raw_micro); SUM(raw_fp); SUM(inc_micro); SUM(inc_fp); SUM(strict_micro); SUM(strict_fp);
                #undef SUM
            }
        }
        return 0;
    } catch (const std::bad_alloc&) {return 3;}
}

// Count the exact doubled number of concordant pairs as three additive terms.
// Each term includes the within-branch comparison of its first branch.
extern "C" int cube_roc(int a,int rows,int bins,const u32* score,const u8* group,
                          const u8* truth,u32* result) {
    if (a<=0 || rows<=1 || rows>32767 || bins<=0) return 1;
    try {
        const int m=3*a;
        std::vector<u32> twice(m), total(std::size_t(m)*m);
        // Negatives with strictly smaller score contribute two, ties contribute one.
        for(int r=0;r<rows;++r) if (!truth[r])
            for(int i=0;i<a;++i) twice[group[r]*a+i]+=2;
        events(a,rows,bins,score,group,[&](auto first,auto end){
            for (auto e=first;e!=end;++e) if (!truth[e->sample]) --twice[e->cell];
            for (auto e=first;e!=end;++e) if (truth[e->sample]) {
                auto p=total.data()+m*e->cell;
                for (int j=0;j<m;++j) p[j]+=twice[j];
            }
            for (auto e=first;e!=end;++e) if (!truth[e->sample]) --twice[e->cell];
        });
        for (int g=0;g<3;++g) for (int i=0;i<a;++i) for (int j=0;j<a;++j) {
            const int x=g*a+i,y=((g+1)%3)*a+j;
            *result++ = total[x*m+x]+total[x*m+y]+total[y*m+x];
        }
        return 0;
    } catch (const std::bad_alloc&) {return 3;}
}

// Precision at each positive position equals the positive fraction at or above that
// score. Emit two additive (positive,total) prefix counts, packed as 16-bit halves.
extern "C" int cube_ap(int a,int rows,int bins,const u32* score,const u8* group,
                         const u8* truth,double* result) {
    if(a<=0 || rows<=1 || rows>32767 || bins<=0) return 1;
    try {
        std::vector<int> index(rows,-1),type;
        for(int r=0;r<rows;++r) if (truth[r]) {
            index[r]=int(type.size());
            type.push_back(group[r]);
        }
        const int positives=int(type.size());
        if (positives==0 || positives==rows) return 2;
        const std::size_t square=std::size_t(a)*a;
        std::vector<u32> entries(3*a), terms(2*square*positives);
        events(a,rows,bins,score,group,[&](auto first,auto end){
            for(auto e=first;e!=end;++e) entries[e->cell]+=truth[e->sample]?65537u:1u;
            for(auto e=first;e!=end;++e) if(truth[e->sample]) {
                const int n=index[e->sample];
                const int i=int(e->cell)%a;
                const auto own=entries[e->cell];
                auto block=terms.data()+2*n*square;
                if(type[n]==2) {
                    for(int t=0;t<a;++t) {
                        block[t*a+i]=own+entries[t];
                        block[square+t*a+i]=entries[a+t];
                    }
                } else {
                    auto ptr=block+i*a;
                    const auto other=entries.data()+(1-type[n])*a;
                    for (int t=0;t<a;++t) {
                        ptr[t]=own+other[t];
                        ptr[square+t]=entries[2*a+t];
                    }
                }
            }
        });
        for(int l=0;l<a;++l) for(int u=0;u<a;++u,result+=a) {
            std::fill(result,result+a,0.);
            for(int n=0;n<positives;++n) {
                const auto block=terms.data()+2*n*square;
                if(type[n]==2) {
                    const auto x=block+l*a, y=block+square+u*a;
                    for (int b=0;b<a;++b) {
                        const int pair=int(x[b]+y[b]);
                        result[b]+=double(pair>>16)/(pair&65535);
                    }
                } else {
                    const int first=type[n]?u:l, second=type[n]?l:u;
                    const auto anchor=block+first*a;
                    const auto x=anchor[second];
                    const auto y=anchor+square;
                    for(int b=0;b<a;++b) {
                        const int pair=int(x+y[b]);
                        result[b]+=double(pair>>16)/(pair&65535);
                    }
                }
            }
            for(int b=0;b<a;++b) result[b]/=positives;
        }
        return 0;
    } catch (const std::bad_alloc&) {return 3;}
}

// Independently replay selected triples using the signed P33 exact bins. This path
// does not use the fast cumulative alarm or pairwise ranking calculation above.
#include "../tri_everywhere/te_points.cpp"

extern "C" int cube_detail(int a,int ncal,int ntest,int bins,int rows,
               const u32* ranks,const u32* merged,const u8* group,const u8* y,
               const std::uint16_t* ids,double* out) {
    if(a<1 || ncal<1 || ntest<2 || bins<1 || rows<1) return 1;
    try {
        Bins distribution(bins);
        Count total;
        std::vector<Count> label;
        std::vector<u32> cal(ncal);
        for (int r=0;r<ntest;++r) {
            Count c{y[r]==0,y[r]>0,y[r]==1};
            label.push_back(c);
            total+=c;
        }
        const auto at=(95*ncal+99)/100-1;
        for (int i=0;i<rows;++i,ids+=3,out+=13) {
            if(ids[0]>=a || ids[1]>=a || ids[2]>=a) return 2;
            for (int r=0;r<ncal;++r) cal[r]=ranks[r*a+ids[group[r]]];
            std::nth_element(cal.begin(),cal.begin()+at,cal.end());
            for (int r=0;r<ntest;++r) {
                const int j=ncal+r;
                distribution.add(ranks[j*a+ids[group[j]]],label[r]);
            }
            Summary raw(total,cal[at]),smooth(total,merged[cal[at]]);
            distribution.summarize(merged,raw,smooth);
            out[0]=raw.strict.micro; out[1]=raw.strict.normal; out[2]=raw.strict.positive;
            out[3]=smooth.strict.micro+smooth.at_cut.micro;
            out[4]=smooth.strict.normal+smooth.at_cut.normal;
            out[5]=smooth.strict.micro; out[6]=smooth.strict.normal;
            out[7]=raw.auc(); out[8]=raw.ap(); out[9]=raw.micro_five;
            out[10]=smooth.auc(); out[11]=smooth.ap(); out[12]=smooth.micro_five;
        }
        return 0;
    } catch (const std::bad_alloc&) {return 3;}
}
