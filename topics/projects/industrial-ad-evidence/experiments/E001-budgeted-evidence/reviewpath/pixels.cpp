// DINO34. Ordered union under one shared quadratic metric, with exact raster ties.
// Independent of labels, images, DINO and other requests.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <utility>
#include <vector>

namespace {
using i64 = std::int64_t;
using Item = std::pair<i64, int>;
struct Point {
    int y, x;
};
struct Metric {
    i64 u, v, scale;
    bool axis;
    // Invoked only with |dy|, |dx| <= 2*840*275. Before subtraction
    // the larger term is at most 8*(2*839^2)*(2*840*275)^2 < 2^63.
    i64 operator()(i64 dy, i64 dx) const {
        const i64 z = 4*scale*(dy*dy + dx*dx);
        if (!axis) return z;
        const i64 dot = dy*u + dx*v;
        return z-3*dot*dot;
    }
};
}  // namespace

extern "C" int ordered_pixels(int n, int first, int second, int mode, int k, std::int32_t *out) {
    if (!out || n<1 || n>840 || first<0 || second<0 || first>=n*n || second>=n*n
        || mode<0 || mode>2 || k<1 || k>8192) return -1;
    const int stride=2*n;
    const int uy=second/n-first/n, ux=second%n-first%n;
    const int g=std::gcd(uy,ux);
    i64 u=g?uy/g:0, v=g?ux/g:1;
    if (mode==2) { const auto tmp=u; u=-v; v=tmp; }
    if (!mode) { u=0; v=1; }
    const Metric metric{u,v,u*u+v*v,mode!=0};
    auto center=[=](int a) {
        return Point{(2*(a/n)+1)*1024,(2*(a%n)+1)*1024};
    };
    const std::array<Point,2> c{center(first),center(second)};
    std::vector<Item> entries;
    entries.reserve(k*3);
    int r=static_cast<int>(std::sqrt(k*.18))+2;
    for (;;) {
        entries.clear();
        // The least eigenvalue is scale, or 4*scale for circles.
        // Any pixel outside the bounded square is above the running cutoff.
        const int radius=mode?static_cast<int>(std::ceil(std::sqrt(2.)*r)):r;
        const i64 lim=i64(stride)*radius;
        const i64 cutoff=metric.scale*(mode?2:4)*i64(stride)*stride*r*r;
        for (int j=0;j<2;++j) {
            if (j && first==second) break;
            const int y0=c[j].y/stride, x0=c[j].x/stride;
            const int endy=std::min(1023,y0+radius), endx=std::min(1023,x0+radius);
            for (int y=std::max(0,y0-radius);y<=endy;++y) {
                const int yy=(2*y+1)*n;
                const int other_y=yy-c[1-j].y;
                const bool overlap=std::abs(other_y)<=lim;
                for (int x=std::max(0,x0-radius);x<=endx;++x) {
                    const int xx=(2*x+1)*n;
                    const auto cost=metric(yy-c[j].y,xx-c[j].x);
                    if (cost>cutoff) continue;
                    const int other_x=xx-c[1-j].x;
                    if (overlap && std::abs(other_x)<=lim) {
                        const auto alt=metric(other_y,other_x);
                        if (alt<cost || (j && alt==cost)) continue;
                    }
                    entries.emplace_back(cost, y*1024+x);
                }
            }
        }
        if (static_cast<int>(entries.size())>=k) {
            if (static_cast<int>(entries.size())>k)
                std::nth_element(entries.begin(),entries.begin()+k,entries.end());
            std::sort(entries.begin(),entries.begin()+k);
            for (int i=0;i<k;++i) out[i]=entries[i].second;
            return r;
        }
        // At r=192 an inward 91 x 91 square fits even in the narrow
        // direction of a 2:1 ellipse. Its area is greater than 8192.
        if (r>=192) return -2;
        r=std::min(192,(r*3+1)/2);
    }
}
