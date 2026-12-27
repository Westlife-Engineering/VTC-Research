// E003 R12. Inputs are contiguous FP32 arrays validated by joint.py.
#include <algorithm>
#include <array>
#include <cstdint>
#include <numeric>

namespace {
constexpr int N = 576;
enum Mode { Joint = 0, Frozen = 1, Diverse = 2 };
using Values = std::array<float, N>;

struct Stats {
    std::int32_t lt = 0, eq = 0, gt = 0, monotone = 1;
    float last = 2.0f;

    void record(float a, float d, float score) {
        if (a < d) ++lt;
        else if (a > d) ++gt;
        else ++eq;
        if (score > last) monotone = 0;
        last = score;
    }
};
}  // namespace

extern "C" int joint_select(int k, int mode, const float* a, const float* gram,
                            std::int64_t* order, Stats* stats) noexcept {
    if (k < 1 || k > N || mode < Joint || mode > Diverse || !a || !gram || !order)
        return -1;
    if (stats) *stats = Stats{};
    int last = static_cast<int>(std::max_element(a, a + N) - a);
    order[0] = last;
    if (k == 1) return 0;

    Values d, scores;
    d.fill(2.0f);
    for (int step = 1; step < k; ++step) {
        const float* row = gram + N * last;
        // -1 stays smaller than all legal distances under every future minimum.
        d[last] = -1.0f;
        for (int i = 0; i < N; ++i) {
            const float distance = 1.0f - std::clamp(row[i], -1.0f, 1.0f);
            d[i] = std::min(d[i], distance);
            scores[i] = mode == Diverse ? d[i] : std::min(a[i], d[i]);
        }
        if (mode == Frozen) {
            std::array<int, N> indices;
            std::iota(indices.begin(), indices.end(), 0);
            const auto better = [&](int i, int j) {
                return scores[i] > scores[j] || (scores[i] == scores[j] && i < j);
            };
            std::partial_sort(indices.begin(), indices.begin() + k - 1, indices.end(), better);
            for (int t = 1; t < k; ++t) {
                const int winner = indices[t - 1];
                order[t] = winner;
                if (stats) stats->record(a[winner], d[winner], scores[winner]);
            }
            return 0;
        }
        last = static_cast<int>(std::max_element(scores.begin(), scores.end()) - scores.begin());
        order[step] = last;
        if (stats) stats->record(a[last], d[last], scores[last]);
    }
    return 0;
}
