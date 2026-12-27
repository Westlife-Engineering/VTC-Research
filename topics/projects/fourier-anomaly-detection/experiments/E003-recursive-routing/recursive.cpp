// E003 intervention: only the rank used to choose the risk coefficient changes.
#include <algorithm>
#include <cstdint>
#include <numeric>
#include <vector>

namespace {
using Index = std::vector<int>;

// Integer twice-midranks. Both criteria have the same positive denominator.
void midranks(const Index& order, const float* x, Index& ranks) {
    const int m = static_cast<int>(order.size());
    for (int a = 0; a < m;) {
        int b = a + 1;
        while (b < m && x[order[b]] == x[order[a]]) ++b;
        for (int u = a; u < b; ++u) ranks[order[u]] = a + b - 1;
        a = b;
    }
}

void run(int n, int k, int m, int mode, const float* a, const float* distances,
         const float* refs, std::int64_t* result, std::int32_t* trace) {
    // Keep the highest anomaly (and smallest raster ID on ties) at the back.
    Index active(n), position(n), ar(n), dr(n);
    std::iota(active.begin(), active.end(), 0);
    std::sort(active.begin(), active.end(), [a](int x, int y) {
        return a[x] < a[y] || (a[x] == a[y] && x > y);
    });
    const Index global(active.rbegin(), active.rend());
    for (int i = 0; i < n; ++i) position[global[i]] = i + 1;
    result[0] = global[0];
    active.pop_back();

    Index by_d(active), changed, merged;
    changed.reserve(n);
    merged.reserve(n);
    const float* initial = distances + global[0] * n;
    std::vector<float> d(initial, initial + n);
    const auto nearer = [&](int x, int y) {
        return d[x] < d[y] || (d[x] == d[y] && x < y);
    };
    std::sort(by_d.begin(), by_d.end(), nearer);

    int previous = 0, numerator = 0;
    for (int t = 2; t <= k; ++t) {
        const int j = position[active.back()];
        const int used = mode == 0 ? j : (mode == 1 ? t : 2);
        // Exactly t-1 previous selections imply 2 <= j <= t. Row 0 is rank 2.
        if (used != previous) {
            const float* row = refs + (used - 2) * m;
            const float target = a[global[used - 1]];
            numerator = 0;
            for (int b = 0; b < m; ++b)
                numerator += (row[b] < target) + (row[b] <= target);
            previous = used;
        }
        if (trace) {
            *trace++ = j;
            *trace++ = used;
            *trace++ = numerator;
        }

        midranks(active, a, ar);
        midranks(by_d, d.data(), dr);
        std::int64_t high = -1;
        auto winner = active.begin();
        const std::int64_t wa = numerator, wd = 2 * m - numerator;
        for (auto it = active.begin(); it != active.end(); ++it) {
            const int i = *it;
            const auto score = wa * ar[i] + wd * dr[i];
            if (score > high || (score == high && i < *winner)) {
                winner = it;
                high = score;
            }
        }
        const int picked = *winner;
        result[t - 1] = picked;
        if (t == k) return;
        active.erase(winner);

        // Preserve the sorted part of D and merge only rows whose minima fell.
        const float* row = distances + picked * n;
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
            merged.resize(active.size());
            std::merge(by_d.begin(), by_d.end(), changed.begin(), changed.end(), merged.begin(), nearer);
            merged.swap(by_d);
        }
    }
}
}  // namespace

extern "C" int recursive_select(int n, int k, int m, int mode, const float* a,
                                const float* distances, const float* refs,
                                std::int64_t* result, std::int32_t* trace) {
    if (k < 2 || k > n || n > 576 || m < 2 || m > 65536 || mode < 0 || mode > 2) return -1;
    try {
        run(n, k, m, mode, a, distances, refs, result, trace);
        return 0;
    } catch (...) {
        return -2;
    }
}
