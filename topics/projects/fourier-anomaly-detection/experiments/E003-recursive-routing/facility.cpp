// E003 R67. Demand j uses row j, representative i uses column i.
#include <algorithm>
#include <cstdint>
#include <numeric>
#include <vector>

namespace {
enum Mode { RevAllA, RevOwnA, RevAll2, RevOwn2, ForwardA, Forward2, FrozenA };

struct Stats {
    double phi_initial = 0, phi_final = 0;
    std::int32_t disagreements = 0, strict_disagreements = 0;
    std::int32_t cap_strict = 0, cap_equal = 0;
};

using Mask = std::vector<unsigned char>;

void forward(int n, int k, bool frozen, const std::vector<float>& d,
             const std::vector<double>& cap, Mask& kept,
             std::int64_t* steps, double* costs, double* scores) {
    std::vector<double> u = cap, gain(n);
    for (int j = 0; j < n; ++j) {
        const float* row = d.data() + j * n;
        for (int i = 0; i < n; ++i)
            gain[i] += std::max(0.0, u[j] - row[i]);
    }
    for (int t = 0; t < k; ++t) {
        int win = -1;
        for (int i = 0; i < n; ++i)
            if (!kept[i] && (win < 0 || gain[i] > gain[win])) win = i;
        kept[win] = 1;
        steps[t] = win;
        scores[t] = gain[win];
        double drop = 0;
        for (int j = 0; j < n; ++j) {
            const float* row = d.data() + j * n;
            const double next = row[win], old = u[j];
            if (next >= old) continue;
            drop += old - next;
            u[j] = next;
            if (frozen || t + 1 == k) continue;
            // Only changed demands affect the next round. Subtract their
            // exact loss of voting power, including on already chosen columns.
            for (int i = 0; i < n; ++i)
                gain[i] -= std::max(0.0, old - std::max(next, double(row[i])));
        }
        costs[t] = drop;
    }
}

// For each demand keep one nearest representative outside a lazy min heap
// of alternatives. The diagonal is zero, so a live demand owns itself even
// when it has identical copies. Equal nearest distances contribute zero.
struct Neighbors {
    int owner;
    std::vector<int> rest;
    const float* row;
    struct Compare {
        const float* row;
        bool operator()(int i, int j) const { return row[i] > row[j]; }
    };

    Neighbors(int j, int n, const float* distances) : owner(j), row(distances) {
        rest.reserve(n - 1);
        for (int i = 0; i < n; ++i)
            if (i != j) rest.push_back(i);
        std::make_heap(rest.begin(), rest.end(), Compare{row});
    }

    int pop() {
        std::pop_heap(rest.begin(), rest.end(), Compare{row});
        int x = rest.back();
        rest.pop_back();
        return x;
    }

    double loss(const Mask& kept, double cap) {
        // Called only with at least two live representatives. If the owner
        // left, the heap contains both its successor and a live alternative.
        if (!kept[owner]) {
            while (!kept[rest.front()]) pop();
            owner = pop();
        }
        while (!kept[rest.front()]) pop();
        return std::min(cap, double(row[rest.front()])) -
               std::min(cap, double(row[owner]));
    }
};

void reverse_delete(int n, int k, bool own, const std::vector<float>& d,
                    const std::vector<double>& cap, Mask& kept,
                    std::int64_t* steps, double* costs, double* scores, Stats& stats) {
    if (k == n) return;
    std::vector<Neighbors> rows;
    rows.reserve(n);
    for (int j = 0; j < n; ++j) rows.emplace_back(j, n, d.data() + j * n);
    std::vector<double> loss(n), self(n);
    for (int t = 0; t < n - k; ++t) {
        std::fill(loss.begin(), loss.end(), 0.0);
        int by_self = -1;
        for (int j = 0; j < n; ++j) {
            const double delta = rows[j].loss(kept, cap[j]);
            loss[rows[j].owner] += delta;
            if (!kept[j]) continue;
            self[j] = delta;
            if (by_self < 0 || delta < self[by_self]) by_self = j;
        }
        int by_all = -1;
        for (int i = 0; i < n; ++i)
            if (kept[i] && (by_all < 0 || loss[i] < loss[by_all])) by_all = i;
        stats.disagreements += by_self != by_all;
        stats.strict_disagreements += loss[by_self] > loss[by_all];
        const int win = own ? by_self : by_all;
        steps[t] = win;
        costs[t] = loss[win];  // Always on the fixed set of n demands.
        scores[t] = own ? self[win] : loss[win];
        kept[win] = 0;
    }
}
}  // namespace

extern "C" int facility_select(int n, int k, int mode, const float* a, const float* gram,
                               std::int64_t* steps, double* costs, double* scores,
                               Stats* stats) noexcept {
    if (n < 1 || n > 576 || k < 1 || k > n || mode < RevAllA || mode > FrozenA ||
        !a || !gram || !steps || !costs || !scores || !stats) return -1;
    try {
        *stats = Stats{};
        const bool reverse = mode <= RevOwn2;
        const bool bounded = mode != RevAll2 && mode != RevOwn2 && mode != Forward2;
        std::vector<double> cap(n, 2.0);
        std::vector<float> d(n * n);
        for (int j = 0; j < n; ++j) {
            if (bounded) cap[j] = a[j];
            for (int i = 0; i < n; ++i)
                d[j*n+i] = i == j ? 0.0f : 1.0f - std::clamp(gram[j*n+i], -1.0f, 1.0f);
        }
        Mask kept(n, reverse);
        if (reverse) {
            reverse_delete(n, k, mode == RevOwnA || mode == RevOwn2,
                           d, cap, kept, steps, costs, scores, *stats);
        } else {
            stats->phi_initial = std::accumulate(cap.begin(), cap.end(), 0.0);
            forward(n, k, mode == FrozenA, d, cap, kept, steps, costs, scores);
        }
        // Recompute from the final set, independently of the marginal sums.
        std::vector<int> ids;
        for (int i = 0; i < n; ++i)
            if (kept[i]) ids.push_back(i);
        for (int j = 0; j < n; ++j) {
            if (kept[j]) continue;  // self-distance is zero
            float best = 2.0f;
            for (int i : ids) best = std::min(best, d[j*n+i]);
            stats->phi_final += std::min(cap[j], double(best));
            stats->cap_strict += a[j] < best;
            stats->cap_equal += a[j] == best;
        }
        return 0;
    } catch (...) {
        return -2;
    }
}
