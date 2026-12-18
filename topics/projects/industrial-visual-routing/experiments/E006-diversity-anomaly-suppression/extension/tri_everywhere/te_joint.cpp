// P33. Compute the joint success bitmap and counts against each reference.
#include <algorithm>
#include <cstdint>
#include <cstring>

namespace {
constexpr int N=2001;
using i16=std::int16_t;
using u8=std::uint8_t;
using u16=std::uint16_t;
using u32=std::uint32_t;
using addr=std::uintptr_t;
}

extern "C" int joint_outcomes(int n,int products,int ap,const addr *ptr,const int *den,
        const u16 *ref_tp,const u16 *ref_fp,const double* ref_rank,i16* wins,u8* bitmap) {
    if (ap ? products!=1 : !(products==12 || products==15)) return 1;
    alignas(64) u16 tp[N],fp[N];
    alignas(64) double rank[N];
    for(int s=0;s<n;++s) {
        std::fill_n(bitmap,250,0);
        if(ap) {
            auto values=reinterpret_cast<const double*>(ptr[0]);
            std::copy_n(values,N,rank);
        } else {
            std::fill_n(tp,N,0); std::fill_n(fp,N,0); std::fill_n(rank,N,0.);
            for(int p=0;p<products;++p) {
                auto values=reinterpret_cast<const u32*>(ptr[p]);
                const int* divisor=den+p*N;
                for(int j=0;j<N;++j) {
                    u32 x=values[j];
                    tp[j]+=x&255u;
                    fp[j]+=(x>>8)&255u;
                    rank[j]+=static_cast<double>(x>>16)/divisor[j];
                }
            }
            for(int j=0;j<N;++j) rank[j]/=products;
        }
        for(int c=0;c<26;++c) {
            int k=c*N,accepted=0;
            if(ap) {
                for(int j=1;j<N;++j) accepted+=int(rank[j]>ref_rank[k+j]);
            } else {
                for(int j=1;j<N;++j)
                    accepted+=int((tp[j]>ref_tp[k+j]) & (fp[j]<=ref_fp[k+j])
                                   & (rank[j]-ref_rank[k+j]>=-1.e-14));
            }
            wins[c]=static_cast<i16>(accepted);
        }
        const int k=24*N;
        int good_tp=0,good_fp=0,good_auc=0,only_fp=0,both=0;
        for(int j=0;j<N;++j) {
            bool pass=false;
            if(ap) pass=rank[j]>ref_rank[k+j];
            else {
                const bool a=tp[j]>ref_tp[k+j],b=fp[j]<=ref_fp[k+j],c=rank[j]-ref_rank[k+j]>=-1.e-14;
                pass=a&b&c;
                if(j>0) {
                    good_tp+=int(a); good_fp+=int(b); good_auc+=int(c);
                    only_fp+=int(a & (!b) & c);
                }
            }
            if(j==0 && !pass) return 2;
            if(j>0 && pass) {
                bitmap[(j-1)>>3]|=static_cast<u8>(128u>>((j-1)&7));
                ++both;
            }
        }
        if(both!=wins[24]) return 3;
        wins[26]=ap?-1:good_tp; wins[27]=ap?-1:good_fp;
        wins[28]=ap?-1:good_auc; wins[29]=ap?-1:only_fp;
        bitmap+=250; wins+=30; ptr+=products;
    }
    return 0;
}
