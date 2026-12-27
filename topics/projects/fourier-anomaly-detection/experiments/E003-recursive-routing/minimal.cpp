// E003 PLAN §2. Python validates array layout, finite inputs, budget and weights.
#include <algorithm>
#include <cstdint>
#include <numeric>
#include <vector>

namespace {
using Indices = std::vector<int>;
using Scores = std::vector<std::int64_t>;
enum Mode { Update = 0, Frozen = 1, Mean = 2 };

// Twice the zero-based midrank of each candidate. The omitted denominator
// 2*(remaining-1) is common to both terms. A singleton has rank zero.
template<class T>
void rank(const Indices& sorted, const T* value, std::vector<int>& ranks) {
    const int size = static_cast<int>(sorted.size());
    for (int lo = 0; lo < size; ) {
        int hi = lo + 1;
        while (hi < size && value[sorted[hi]] == value[sorted[lo]]) ++hi;
        for (int i = lo; i < hi; ++i) ranks[sorted[i]] = lo + hi - 1;
        lo = hi;
    }
}

void choose(int n, int k, int mode, std::int64_t wa, std::int64_t wd,
            const float* anomaly, const float* distance, std::int64_t* order) {
    const int first = std::max_element(anomaly, anomaly + n) - anomaly;
    order[0] = first;
    if (k == 1) return;

    Indices by_a(n), by_d, changed, merged;
    std::iota(by_a.begin(), by_a.end(), 0);
    by_a.erase(by_a.begin() + first);
    by_d = by_a;
    changed.reserve(n);
    merged.reserve(n);
    std::vector<int> ar(n), dr(n);
    Scores scores(n);
    std::vector<double> d(n);
    for (int i : by_d) {
        const float* row = distance + static_cast<std::size_t>(i) * n;
        if (mode == Mean) {
            double sum = 0;
            for (int j = 0; j < n; ++j) if (j != i) sum += row[j];
            d[i] = sum / (n - 1);
        } else {
            d[i] = distance[static_cast<std::size_t>(first) * n + i];
        }
    }

    const auto nearer = [&](int i, int j) { return d[i] < d[j]; };
    const auto better = [&](int i, int j) {
        return scores[i] > scores[j] || (scores[i] == scores[j] && i < j);
    };
    std::sort(by_a.begin(), by_a.end(), [&](int i, int j) { return anomaly[i] < anomaly[j]; });
    std::sort(by_d.begin(), by_d.end(), nearer);

    for (int step = 1; step < k; ++step) {
        rank(by_a, anomaly, ar);
        rank(by_d, d.data(), dr);
        for (int i : by_a) scores[i] = wa * ar[i] + wd * dr[i];
        if (mode != Update) {
            std::sort(by_a.begin(), by_a.end(), better);
            std::copy_n(by_a.begin(), k - 1, order + 1);
            return;
        }
        auto winner = std::min_element(by_a.begin(), by_a.end(), better);
        const int picked = *winner;
        order[step] = picked;
        if (step + 1 == k) return;
        by_a.erase(winner);

        // Removing the winner preserves A order. Only decreases in D need
        // sorting. Merge these cells back before reranking both *full* lists.
        const float* row = distance + static_cast<std::size_t>(picked) * n;
        changed.clear();
        auto keep = by_d.begin();
        for (int i : by_d) {
            if (i == picked) continue;
            if (row[i] < d[i]) {
                d[i] = row[i];
                changed.push_back(i);
            } else {
                *keep++ = i;
            }
        }
        by_d.erase(keep, by_d.end());
        if (!changed.empty()) {
            std::sort(changed.begin(), changed.end(), nearer);
            merged.resize(by_a.size());
            std::merge(by_d.begin(), by_d.end(), changed.begin(), changed.end(), merged.begin(), nearer);
            merged.swap(by_d);
        }
    }
}
}  // namespace

extern "C" int minimal_select(int n, int k, int mode, std::int64_t wa, std::int64_t wd,
                              const float* anomaly, const float* distance, std::int64_t* order) {
    try {
        choose(n, k, mode, wa, wd, anomaly, distance, order);
        return 0;
    } catch (...) {
        return -1;  // Never unwind through ctypes.
    }
}
