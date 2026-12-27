// Ordered union on the original 1024 grid. Inverse translation uses rational
// coordinates, so a tie has exactly the same meaning as D34 at zero shift.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <utility>
#include <vector>
using i64=std::int64_t;
using wide=__int128_t;

extern "C" int ranked(int side,int a,int b,int axis,int dy,int dx,
                      int y0,int y1,int x0,int x1,int* result){
    const int n=side/14*15;
    if((side!=672 && side!=784) || a<0 || b<0 || a>=n*n || b>=n*n ||
       std::abs(dy)>28 || std::abs(dx)>28 || y0<0 || y1>1024 || x0<0 || x1>1024 ||
       !result || (axis!=0 && axis!=1)) return -1;
    // Common denominator is 28*n, since 28*n/side = 30.
    const i64 stride=28*n;
    const i64 cy[2]={1024*(14*(2*(a/n)+1)-30*dy),
                     1024*(14*(2*(b/n)+1)-30*dy)};
    const i64 cx[2]={1024*(14*(2*(a%n)+1)-30*dx),1024*(14*(2*(b%n)+1)-30*dx)};
    const i64 u=b/n-a/n,v=b%n-a%n;
    const i64 scale=axis?u*u+v*v:1;
    if(scale==0) return -2;
    auto distance=[&](i64 y,i64 x,int j){
        const i64 p=y-cy[j],q=x-cx[j];
        wide z=wide(4)*scale*(p*p+q*q);
        if(axis){wide proj=u*p+v*q; z-=3*proj*proj;}
        return z;
    };
    using Entry=std::pair<wide,int>;
    std::vector<Entry> candidates;
    candidates.reserve(5000);
    for(i64 r=axis?28:20;r<320;r=(3*r+1)/2){
        candidates.clear();
        // Minimum eigenvalue is scale for the ellipse, 4 for circles.
        const wide cut=wide(axis?1:4)*scale*stride*stride*r*r;
        for(int j=0;j<2;++j){
            const int row=cy[j]/stride,col=cx[j]/stride;
            for(int y=std::max(y0,int(row-r-1));y<std::min(y1,int(row+r+2));++y){
                const i64 yy=(2*y+1)*stride/2;
                for(int x=std::max(x0,int(col-r-1));x<std::min(x1,int(col+r+2));++x){
                    const i64 xx=(2*x+1)*stride/2;
                    auto da=distance(yy,xx,j);
                    if(da>cut)continue;
                    auto db=distance(yy,xx,1-j);
                    if(da>db || (j && da==db)) continue;
                    candidates.emplace_back(da,y*1024+x);
                }
            }
        }
        if(candidates.size()>=2048){
            auto end=candidates.begin()+2048;
            if(end!=candidates.end())std::nth_element(candidates.begin(),end,candidates.end());
            std::sort(candidates.begin(),end);
            for(int i=0;i<2048;++i) result[i]=candidates[i].second;
            return r;
        }
    }
    return -3;
}
