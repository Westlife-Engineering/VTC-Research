// CDF of a recalibrated empirical quantile with independent categorical answers.
// Rows of weight (an endpoint's probabilities) are in descending score order.
#include <algorithm>
#include <cmath>
#include <vector>

extern "C" int tail_cdf(int n,int b,int events,int levels,int tail,
                       const int *image,const int *end,const double *weight,double *out) {
    if (n<=0 || b<=0 || events<=0 || levels<=0 || tail<0 || tail>=n) return 1;
    int consumed=0;
    std::vector<double> mass(n*b), coeff((tail+1)*b);
    std::vector<int> active;
    std::vector<unsigned char> seen(n);
    for(int level=0; level<levels; ++level) {
        if(end[level]<consumed || end[level]>events) return 2;
        while(consumed<end[level]) {
            int i=image[consumed];
            if(i<0 || i>=n) return 3;
            if(!seen[i]) {active.push_back(i);seen[i]=1;}
            for(int j=0;j<b;++j) {
                mass[i*b+j]+=weight[consumed*b+j];
                if(!(mass[i*b+j]>=0. && mass[i*b+j]<=1.+1.e-11)) return 4;
                mass[i*b+j]=std::min(1., mass[i*b+j]);
            }
            ++consumed;
        }
        std::fill(coeff.begin(),coeff.end(),0.);
        std::fill(coeff.begin(),coeff.begin()+b,1.);
        int cap=0;
        for(int i: active) {
            const double *m=&mass[i*b];
            cap=std::min(tail,cap+1);
            for(int h=cap;h>0;--h) {
                double *a=&coeff[h*b];
                const double *prev=a-b;
                for(int j=0;j<b;++j) a[j]=prev[j]*m[j]+a[j]*(1.-m[j]);
            }
            for(int j=0;j<b;++j) coeff[j]*=(1.-m[j]);
        }
        double *z=out+level*b;
        std::fill(z,z+b,0.);
        for(int h=0;h<=cap;++h)
            for(int j=0;j<b;++j) z[j]+=coeff[h*b+j];
    }
    return 0;
}
