// D60e. Integer lattice for exact top K, interval boxes for continuous centres.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>
#include <cassert>
#include <utility>
#include <array>

using I=std::int64_t;
constexpr I S=53760; // 16*2*112*15. A pixel centre is at S*(i+1/2).
struct Point{I y,x;};
struct Box{I l,b,r,t;};  // minimum y,x and maximum y,x
struct Tile{Box box; Point p; I d,r; int u;};
struct Span{int l,r;};
struct Tot{int n=0,m=0;};
inline I sq(I a){return a*a;}
inline I root(I a){
    I b=std::sqrt(double(a));
    while(sq(b)>a) --b;
    while(sq(b+1)<=a) ++b;
    return b;
}
inline I up(I a){I b=root(a);return b+(sq(b)!=a);}
inline I dist(Point a,Point b){return sq(a.y-b.y)+sq(a.x-b.x);}
inline int start(I a){return int(std::max(I(0),a+S/2-1)/S);}
inline int stop(I a,int n){return int(std::min(I(n),(a+S/2)/S));}
struct Frame {
    int h,w,k,need;
    const int* ps;  // native mask cumulative sum per row, shape h x (w+1)
    int lim;
    int tested=0,uncertain=0,witness=0,maxlevel=0;
    Point a{},b{};
    I cap() const {
        // One inward square of this many rows and columns fits by construction.
        I side=up(k);
        return std::min(2*S*side,S*(h+w));
    }
    static Span span(I y,Point p,I q,int w){
        I rem=q-sq(y-p.y);
        if(rem<0) return {0,0};
        I dx=root(rem);
        return {start(p.x-dx),stop(p.x+dx,w)};
    }
    Tot count(Point u,Point v,I q,bool marks=true) const {
        Tot res;
        if(q<0) return res;
        I r=root(q);
        if(u.y>v.y) std::swap(u,v);
        const int y0=start(u.y-r),y1=stop(u.y+r,h);
        const int y2=start(v.y-r),y3=stop(v.y+r,h);
        for(int y=y0;y<std::max(y1,y3);++y){
            if(y>=y1 && y<y2) y=y2;
            if(y>=std::max(y1,y3))break;
            const I yy=y*S+S/2;
            Span s=span(yy,u,q,w),t=span(yy,v,q,w);
            if(s.l>t.l)std::swap(s,t);
            if(t.l<=s.r){s.r=std::max(s.r,t.r);t={0,0};}
            res.n+=s.r-s.l+t.r-t.l;
            if(!marks && res.n>=k) return res;
            if(marks){
                auto line=ps+y*(w+1);
                res.m+=line[s.r]-line[s.l]+line[t.r]-line[t.l];
            }
        }
        return res;
    }
    I upper_radius(Point u,Point v,I top) const {
        // Binary search radius in 1/16 pixels, rounded outwards.
        I lo=0,hi=(top+S/16-1)/(S/16);
        while(hi-lo>1){
            I r=(lo+hi)/2;
            if(count(u,v,sq(r*(S/16)),false).n>=k)hi=r;
            else lo=r;
        }
        return hi*(S/16);
    }
    int exact(Point u,Point v) const {
        I lo=-1,hi=sq(cap());
        while(hi-lo>1){
            I q=(hi+lo)/2;
            if(count(u,v,q,false).n>=k) hi=q;
            else lo=q;
        }
        Tot s=count(u,v,lo);
        assert(s.n<k);
        // The remaining pixels lie on the two boundary circles. Count once in raster order.
        I r=root(hi);
        int yy0=start(std::min(u.y,v.y)-r),yy1=stop(std::max(u.y,v.y)+r,h);
        for(int y=yy0;y<yy1;++y){
            I yy=y*S+S/2;
            std::array<I,4> x={-1,-1,-1,-1};
            int i=0;
            for(auto p:{u,v}){
                I rem=hi-sq(yy-p.y);
                if(rem<0)continue;
                I t=root(rem);
                if(sq(t)!=rem)continue;
                x[i++]=p.x-t;x[i++]=p.x+t;
            }
            std::sort(x.begin(),x.end());
            I last=-1;
            for(I z:x){
                if(z==last || z<S/2 || z>=S*w || z%S!=S/2)continue;
                last=z;
                if(std::min(dist({yy,z},u),dist({yy,z},v))!=hi)continue;
                auto row=ps+y*(w+1);
                int j=z/S;
                s.m+=row[j+1]-row[j];
                if(++s.n==k)return s.m;
            }
        }
        assert(false);
        return -1;
    }
    Tile tile(Box f) const {
        Point p{(f.l+f.r)/2,(f.b+f.t)/2};
        I d=up(sq(f.r-p.y)+sq(f.t-p.x));
        I r=upper_radius(p,p,cap());
        int u=count(p,p,sq(r+2*d)).m;
        return {f,p,d,r,u};
    }
    bool found(Point p,Point q){
        if(!dist(p,q))q.x+=q.x<w*S?1:-1;
        int m=exact(p,q);
        if(m<need)return false;
        a=p;b=q;witness=m;return true;
    }
    int visit(const Tile &u,const Tile &v,int level){
        // 1 witnessed, 0 ruled out, -1 unresolved.
        if(u.u+v.u<need)return 0;
        if(tested>=lim)return -1;
        ++tested;
        maxlevel=std::max(maxlevel,level);
        I d=std::max(u.d,v.d);
        I radius=upper_radius(u.p,v.p,std::min(u.r,v.r));
        if(count(u.p,v.p,sq(radius+2*d)).m<need)return 0;
        if(count(u.p,v.p,sq(radius)).m>=need && found(u.p,v.p))return 1;
        if(level>=32)return -1;
        if(u.d<v.d)return visit(v,u,level);
        Box l=u.box,r=u.box;
        if(l.r-l.l>=l.t-l.b)l.r=r.l=u.p.y;
        else l.t=r.b=u.p.x;
        if(std::max(u.box.r-u.box.l,u.box.t-u.box.b)<=2)return -1;
        int left=visit(tile(l),v,level+1);
        if(left==1 || tested>=lim)return left==1?1:-1;
        int right=visit(tile(r),v,level+1);
        if(right==1)return 1;
        return std::min(left,right);
    }
    int solve(int step) {
        std::vector<Tile> tiles;
        for(int y=0;y<h;y+=step) for(int x=0;x<w;x+=step){
            Tile u=tile({S*y,S*x,S*std::min(h,y+step),S*std::min(w,x+step)});
            tiles.push_back(u);
        }
        std::sort(tiles.begin(),tiles.end(),[](const Tile&u,const Tile&v){return u.u>v.u;});
        // Try distinct centres on and near the heaviest bins before proving impossibility.
        for(int i=0;i<std::min(int(tiles.size()),16);++i){
            if(tiles[i].u>=need && found(tiles[i].p,tiles[i].p))return 1;
            for(int j=0;j<i;++j)
                if(tiles[i].u+tiles[j].u>=need && found(tiles[i].p,tiles[j].p))return 1;
        }
        for(unsigned i=0;i<tiles.size() && 2*tiles[i].u>=need;++i){
            for(unsigned j=i;j<tiles.size() && tiles[i].u+tiles[j].u>=need;++j){
                int code=visit(tiles[i],tiles[j],0);
                if(code==1)return 1;
                if(code<0)++uncertain;
                if(tested>=lim)return -1;
            }
        }
        return uncertain?-1:0;
    }
};
static Frame init(int h,int w,int k,const int* ps,int need,int lim){
    assert(h>0&&w>0&&h<=4224&&w<=4224&&k>0&&k<=h*w);
    assert(2*up(k)<=std::min(h,w));
    return Frame{h,w,k,need,ps,lim};
}
extern "C" int solve(int h,int w,int k,const int* ps,int need,int lim,int step,I* out){
    Frame f=init(h,w,k,ps,need,lim);
    int rc=f.solve(step);
    I tab[]={f.tested,f.uncertain,f.maxlevel,f.witness,f.a.y,f.a.x,f.b.y,f.b.x};
    std::copy(tab,tab+8,out);
    return rc;
}
extern "C" void evaluate(int h,int w,int k,const int* ps,int n,const Point* p,int* out){
    Frame f=init(h,w,k,ps,1,1);
    for(int i=0;i<n;i++){
        Point u=p[2*i],v=p[2*i+1];
        assert(u.y>=0&&u.y<=h*S&&v.y>=0&&v.y<=h*S);
        assert(u.x>=0&&u.x<=w*S&&v.x>=0&&v.x<=w*S);
        out[i]=f.exact(u,v);
    }
}
