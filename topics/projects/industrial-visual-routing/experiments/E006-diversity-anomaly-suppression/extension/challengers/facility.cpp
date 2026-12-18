#include <algorithm>
#include <cstdint>
#include <queue>
#include <vector>

// Accumulate gains in FP64, original demand-index order. A previous gain
// remains an upper bound as coverage only increases at each demand point.
struct Candidate {
    double gain;
    int row;
    int seen;
    bool operator<(const Candidate &other) const {
        if (gain != other.gain) return gain < other.gain;
        return row > other.row;
    }
};
extern "C" int e006_facility(int n, int k, const float *gram,
                            std::int64_t *order, double *gains, double *best) {
    std::vector<double> cover(n*n);
    std::priority_queue<Candidate> heap;
    for (int i=0; i<n; ++i) {
        double gain=0;
        for (int j=0; j<n; ++j) {
            double w=std::clamp(double(gram[j*n+i]),0.,1.);
            cover[i*n+j]=w;
            gain+=w;
        }
        heap.push({gain,i,0});
    }
    int evaluations=n;
    for (int step=0; step<k; ) {
        auto candidate=heap.top();
        heap.pop();
        const double *w=cover.data()+candidate.row*n;
        if (candidate.seen!=step) {
            double gain=0;
            for (int j=0; j<n; ++j) gain+=std::max(0.,w[j]-best[j]);
            if (gain > candidate.gain) return -1;
            ++evaluations;
            heap.push({gain,candidate.row,step});
        } else {
            for (int j=0; j<n; ++j) best[j]=std::max(best[j],w[j]);
            order[step]=candidate.row;
            gains[step++]=candidate.gain;
        }
    }
    return evaluations;
}
