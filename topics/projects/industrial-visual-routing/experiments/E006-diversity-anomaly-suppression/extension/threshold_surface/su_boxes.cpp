// Exact largest all-true rectangles on two irregular threshold axes.
// At each occupied cell store the beginning of its vertical chain.
// Every maximal box is emitted as a bar leaves the increasing-height stack.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

extern "C" int surface_rectangles(int nu, int nt, const double *us, const double *ts,
                                  int n, const int32_t *rows, const int32_t *cols,
                                  int32_t *output, double *metrics) {
    if (nu <= 0 || nt <= 0 || n < 0 || n > int64_t(nu)*nt) return 1;
    std::vector<int> prev(nt,-2), begin(nt,0);
    struct Bar { int start, left; };
    std::vector<Bar> bars;
    bars.reserve(nt);
    int u=-2, t=-2;
    std::fill(output,output+12,-1);
    std::fill(metrics,metrics+3,-1.);
    auto record = [&](Bar bar, int right) {
        int p=bar.start, q=bar.left;
        const double count=double(u-p+1)*(right-q+1);
        // The first and last bins can be unbounded. Interior objectives use
        // only the finite bins of each maximal populated rectangle.
        int a=std::max(1,p), b=u-int(!std::isfinite(us[u]));
        int c=std::max(1,q), d=right-int(!std::isfinite(ts[right]));
        const bool real=a<=b && c<=d;
        const double du=real?us[b]-us[a-1]:0., dt=real?ts[d]-ts[c-1]:0.;
        const double scores[3]={count,real?du*dt:-1.,real?std::min(du*1000.,dt*100.):-1.};
        for(int k=0;k<3;++k){
            if(scores[k]>metrics[k]){
                metrics[k]=scores[k];
                int32_t *v=output+4*k;
                v[0]=k?a:p; v[1]=k?b:u; v[2]=k?c:q; v[3]=k?d:right;
            }
        }
    };
    auto close = [&] {
        while(!bars.empty()){
            record(bars.back(),t); bars.pop_back();
        }
    };
    for(int i=0;i<n;++i){
        int y=rows[i], x=cols[i];
        if(y<0 || y>=nu || x<0 || x>=nt || y<u || (y==u && x<=t)) return 2;
        if(u!=y || x!=t+1) close();
        if(prev[x]!=y-1) begin[x]=y;
        prev[x]=y;
        int start=begin[x], left=x;
        while(!bars.empty() && bars.back().start<=start){
            Bar b=bars.back(); bars.pop_back();
            if(b.start<start) record(b,t);
            left=b.left;
        }
        bars.push_back(Bar{start,left});
        u=y; t=x;
    }
    close();
    return 0;
}
