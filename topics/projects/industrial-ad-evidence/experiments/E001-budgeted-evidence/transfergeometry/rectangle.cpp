// DINO38b. Rank integer pixel centers on a rectangular sensor, raster breaks ties.
// Same orientation and area normalization as D34. This routine sees no mask.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <utility>
#include <vector>

using i64=std::int64_t;
using wide=__int128_t;
using Pair=std::pair<wide,int>;

extern "C" int rect(int h,int w,int n,int first,int last,int square,int mode,int k,
                    std::int32_t *out,double *radii){
    if (std::min(h,w)<100 || std::max(h,w)>4224 || n>960 || n<1 ||
        std::min(first,last)<0 || std::max(first,last)>=n*n || first==last ||
        mode<0 || mode>2 || k<1 || k>50000 || k>h*w) return -1;
    const int g=std::gcd(h,w), stride=2*n;
    const i64 sy=square?w/g:1,sx=square?h/g:1;
    if (std::max(sy,sx)>153) return -2;
    i64 a=i64(last/n-first/n)*h*sy,b=i64(last%n-first%n)*w*sx;
    const auto d=std::gcd(a,b);
    a/=d; b/=d;
    if (mode==2) {i64 tmp=a; a=-b; b=tmp;}
    if (!mode) {a=0;b=1;}
    const wide norm=wide(a)*a+wide(b)*b;
    // |dy|,|dx| <= 1920*4224*153; |a|,|b| <= 960*4224*153.
    // 4*norm*distance^2 < 1e37 < 2^127. Promote before every square.
    auto cost=[=](i64 y,i64 x) {
        wide sq=wide(y)*y+wide(x)*x;
        if (!mode) return 2*sq;
        wide dot=wide(a)*y+wide(b)*x;
        return 4*norm*sq-3*dot*dot;
    };
    const i64 yy[2]={(2*(first/n)+1)*h*sy,(2*(last/n)+1)*h*sy};
    const i64 xx[2]={(2*(first%n)+1)*w*sx,(2*(last%n)+1)*w*sx};
    std::vector<Pair> list;
    list.reserve(k*3);
    i64 rad=std::ceil(std::sqrt(.18*k*sy*sx))+1;
    const wide divisor=2*norm*stride*stride*sy*sx;
    for (int round=1;round<=12;round++){
        list.clear();
        // The smallest eigenvalue of the determinant-one metric is 1/2.
        const i64 bound=mode?std::ceil(std::sqrt(2.)*rad):rad;
        const wide cut=2*norm*stride*stride*rad*rad;
        for (int p=0;p<2;p++){
            const int y0=yy[p]/stride/sy,x0=xx[p]/stride/sx;
            const int ry=bound/sy+1,rx=bound/sx+1;
            for (int y=std::max(0,y0-ry); y<=std::min(h-1,y0+ry);y++){
                const i64 dy=(2*y+1)*n*sy,oy=dy-yy[1-p];
                const bool overlap=std::abs(oy)<=stride*bound;
                for (int x=std::max(0,x0-rx);x<=std::min(w-1,x0+rx);x++){
                    const i64 dx=(2*x+1)*n*sx;
                    wide z=cost(dy-yy[p],dx-xx[p]);
                    if (z>cut) continue;
                    const i64 ox=dx-xx[1-p];
                    if (overlap && std::abs(ox)<=stride*bound){
                        wide other=cost(oy,ox);
                        if (other<z || (p && z==other)) continue;
                    }
                    list.emplace_back(z,y*w+x);
                }
            }
        }
        if (int(list.size())>=k){
            if (int(list.size())>k) std::nth_element(list.begin(),list.begin()+k,list.end());
            std::sort(list.begin(),list.begin()+k);
            for(int j=0;j<k;j++){
                out[j]=list[j].second;
                radii[j]=double(list[j].first)/double(divisor);
            }
            return round;
        }
        rad=(3*rad+1)/2;
    }
    return -3;
}
