// Lossless 60-bit P34 decision using six alarm counts and pairwise rank terms.
// Upper two scratch bits mark KSDD2 near ties. Exact AP is checked in Python.
#include <algorithm>
#include <cstdint>
#include <cmath>
#include <cstddef>

namespace {
using u32=std::uint32_t;
using u64=std::uint64_t;
using i16=std::int16_t;
struct Table {
    const double* cuts;
    const u32* masks;
    u32 ge(double v) const {
        return masks[std::upper_bound(cuts,cuts+24,v)-cuts];
    }
    u32 gt(double v,double eps,u64 bit,u64& scratch) const {
        const int k=std::lower_bound(cuts,cuts+24,v)-cuts;
        if ((k<24 && std::abs(cuts[k]-v)<=eps)||(k>0 && std::abs(cuts[k-1]-v)<=eps))
            scratch|=bit;
        return masks[k];
    }
};

u64 code(const u32* alert,const u32* roc,const u32* ap,const u32* refs) {
    u64 v=alert[0]&roc[0]&ap[0];
    for (int j=0;j<3;++j) {
        auto r=refs[j];
        auto ok=[r](u32 b){return (b&r)==r;};
        u32 flags=(ok(alert[0])?15:0)|(ok(alert[1])?240:0)|(ok(alert[2])?3840:0);
        flags&=(ok(roc[0])?0x333:0)|(ok(roc[1])?0xCCC:0);
        flags&=(ok(ap[0])?0x555:0)|(ok(ap[1])?0xAAA:0);
        v|=u64(flags)<<(24+12*j);
    }
    return v;
}
}

extern "C" int fc_panel(int a,int lo,int hi,int limit,double eps,
    const i16* vis,const i16* mv,const double* va,const double* ma,const double* raw,const double* rounded,
    const u32* alarms,const double* cuts,const u32* masks,const u32* refs,u64* output) {
    if (!(0<=lo&&lo<hi&&hi<=a&&limit>0&&eps>0)) return 1;
    const int n=a*a;
    Table table[6];
    for(int i=0;i<6;++i) table[i]={cuts+i*24,masks+i*25};
    for (int l=lo;l<hi;++l) for(int u=0;u<a;++u) for(int b=0;b<a;++b,vis+=6,mv+=6,++raw,++rounded,++output) {
        u32 hit[3],roc[2],ap[2];
        for(int mode=0;mode<3;++mode) {
            const int j=mode==0?0:mode==1?4:2;
            const auto alarm=[&](const i16* c,int phase) {
                return alarms[(6*phase+j)*limit+c[j]]&alarms[(6*phase+j+1)*limit+c[j+1]];
            };
            if(vis[j]<0||vis[j+1]<0||mv[j]<0||mv[j+1]<0||
               vis[j]>=limit||vis[j+1]>=limit||mv[j]>=limit||mv[j+1]>=limit) return 2;
            hit[mode]=alarm(vis,0)&alarm(mv,1);
        }
        const auto value=[&](const double* array) {
            return (array[l*a+u]+array[n+u*a+b])+array[2*n+b*a+l];
        };
        roc[0]=table[0].ge(value(va))&table[2].ge(value(ma));
        roc[1]=table[1].ge(value(va+3*n))&table[3].ge(value(ma+3*n));
        u64 scratch=0;
        ap[0]=table[4].gt(*raw,eps,u64(1)<<60,scratch);
        ap[1]=table[5].gt(*rounded,eps,u64(1)<<61,scratch);
        *output=code(hit,roc,ap,refs)|scratch;
    }
    return 0;
}
