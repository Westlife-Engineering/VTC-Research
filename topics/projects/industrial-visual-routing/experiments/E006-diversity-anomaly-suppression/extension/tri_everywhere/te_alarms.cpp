// E006 P33. Whole-group, weighted product cutoffs and exact rank numerators.
#include <algorithm>
#include <cstdint>
#include <vector>

namespace {
using u8 = std::uint8_t;
using u16 = std::uint16_t;
using u32 = std::uint32_t;
constexpr int N = 2001;
struct Row {
    double value;
    int pos;
};
struct Draw {
    alignas(64) u16 w[N];
    void reset() { std::fill_n(w,N,u16(0)); }
    void add(const u8 *v) {
        for (int j=0;j<N;++j) w[j]+=v[j];
    }
    void add_if(const u8 *v, const Draw& tail, const u16 *limit) {
        for (int j=0;j<N;++j) w[j]+=(tail.w[j]<=limit[j]) ? v[j] : 0;
    }
    bool unresolved(const u16 *limit) const {
        u16 flags=0;
        for (int j=0;j<N;++j) flags|=(w[j]<=limit[j]);
        return flags!=0;
    }
};
}

extern "C" int product_scores(int n, int cols, int cal, int test,
         const double *values, const u8 *codes, const u8 *labels, const u8 *wc, const u8 *wt,
         const u16 *limit, u32 *packed) {
    if (n<1 || cols<1 || cols>256 || cal<1 || test<1) return 1;
    const int size=cal+test;
    std::vector<Row> scores(size);
    Draw pos,micro,fp,auc,tail,tied,before;
    for (int s=0;s<n;++s) {
        for(int i=0;i<size;++i) scores[i]={values[i*cols+codes[i]],i};
        codes+=size;
        std::sort(scores.begin(),scores.end(),[](const Row& a,const Row& b){return a.value>b.value;});
        pos.reset();
        micro.reset();
        fp.reset();
        auc.reset();
        tail.reset();
        bool open=true;
        int seen=0;
        int cal_seen=0;
        for (int i=0;i<size && seen<test;) {
            int stop=i+1;
            while (stop<size && scores[stop].value==scores[i].value) ++stop;
            bool plus=false,minus=false;
            for(int k=i;k<stop;++k) {
                int p=scores[k].pos-cal;
                if (p<0) {
                    // Count the calibration tie before considering equal test scores.
                    if(open) tail.add(wc+scores[k].pos*N);
                    ++cal_seen;
                } else {
                    plus|=labels[p]>0;
                    minus|=labels[p]==0;
                    ++seen;
                }
            }
            if(open && (plus || minus) && cal_seen>0) open=tail.unresolved(limit);
            if (plus && minus) tied.reset();
            for(int k=i;k<stop;++k) {
                int p=scores[k].pos-cal;
                if (p>=0 && labels[p]>0) {
                    const u8 *w=wt+p*N;
                    if(minus) tied.add(w);
                    else pos.add(w);
                    if(open && labels[p]==1) micro.add_if(w,tail,limit);
                }
            }
            if(minus) {
                if(plus) {
                    for(int j=0;j<N;++j) {
                        before.w[j]=2*pos.w[j]+tied.w[j];
                        pos.w[j]+=tied.w[j];
                    }
                } else {
                    for(int j=0;j<N;++j) before.w[j]=2*pos.w[j];
                }
                for(int k=i;k<stop;++k) {
                    int p=scores[k].pos-cal;
                    if(p<0 || labels[p]!=0) continue;
                    const u8 *w=wt+p*N;
                    for (int j=0;j<N;++j) auc.w[j]+=w[j]*before.w[j];
                    if(open) fp.add_if(w,tail,limit);
                }
            }
            i=stop;
        }
        for (int j=0;j<N;++j)
            packed[j]=static_cast<u32>(micro.w[j])+(static_cast<u32>(fp.w[j])<<8)
                        +(static_cast<u32>(auc.w[j])<<16);
        packed+=N;
    }
    return 0;
}
